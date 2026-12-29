// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Reuse of the partially filled last block of a prompt (OV_GENAI_PARTIAL_TAIL_REUSE).

#include <gtest/gtest.h>

#include <list>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "continuous_batching/cache/block_manager.hpp"
#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "continuous_batching/cache/prefix_offload_hooks.hpp"
#include "sequence_group.hpp"
#include "utils.hpp"

using namespace ov::genai;

namespace {

constexpr size_t kBs = 4;

SequenceGroup::Ptr make_group(const std::vector<int64_t>& tokens, uint64_t id) {
    return std::make_shared<SequenceGroup>(
        id,
        ov::Tensor(ov::element::i64, {tokens.size()}, const_cast<int64_t*>(tokens.data())),
        utils::get_greedy_config());
}

std::vector<int64_t> iota_tokens(size_t count, int64_t first = 0) {
    std::vector<int64_t> tokens(count);
    std::iota(tokens.begin(), tokens.end(), first);
    return tokens;
}

struct Producer {
    SequenceGroup::Ptr group;
    Sequence::Ptr sequence;
    int prompt_block_index = -1;  // physical block that held the end of the prompt right after the prompt forward pass
    std::map<size_t, std::list<size_t>> first_token_copy_map;
};

/// Runs the prompt, then the step of the first generated token, the way the pipeline does (schedule, append_slots,
/// forward, publish).
Producer run_prompt_and_first_token(BlockManager& manager, const std::vector<int64_t>& prompt, uint64_t id) {
    Producer producer;
    producer.group = make_group(prompt, id);
    producer.sequence = producer.group->get_running_sequences().front();
    producer.group->schedule_tokens(prompt.size());
    manager.append_slots(producer.group);
    producer.group->finish_iteration();
    manager.publish_completed_blocks(producer.sequence, 0, prompt.size());
    producer.prompt_block_index = manager.get_block_table(producer.sequence->get_id(), 0).back()->get_index();
    producer.sequence->append_token(99, 0.0f);
    producer.group->schedule_tokens(1);
    producer.first_token_copy_map = manager.append_slots(producer.group);
    producer.group->finish_iteration();
    manager.publish_completed_blocks(producer.sequence, prompt.size(), prompt.size() + 1);
    return producer;
}

struct RecordingObserver : IOverwrittenBlockObserver {
    void on_blocks_overwritten(size_t, const BlocksPerLayer&) override {}
    void on_blocks_published(size_t hash, const BlocksPerLayer&) override {
        published.push_back(hash);
    }
    std::vector<size_t> published;
};

class StoredSource : public IExternalPrefixSource {
public:
    explicit StoredSource(std::set<size_t> stored) : m_stored(std::move(stored)) {}
    bool contains(size_t hash) const override {
        return m_stored.count(hash) != 0;
    }
    bool load_into(size_t hash, size_t) override {
        return m_stored.count(hash) != 0;
    }
    size_t max_prefetch_blocks() const override {
        return 16;
    }
    std::vector<bool> probe(const std::vector<size_t>& chain) override {
        probed_sizes.push_back(chain.size());
        return IExternalPrefixSource::probe(chain);
    }
    std::vector<size_t> probed_sizes;

private:
    std::set<size_t> m_stored;
};

}  // namespace

TEST(TestPartialTailReuse, TheEnvironmentValueIsParsed) {
    EXPECT_FALSE(CacheOrchestrator::parse_partial_tail_reuse(nullptr));
    EXPECT_FALSE(CacheOrchestrator::parse_partial_tail_reuse(""));
    EXPECT_FALSE(CacheOrchestrator::parse_partial_tail_reuse("0"));
    EXPECT_TRUE(CacheOrchestrator::parse_partial_tail_reuse("1"));
}

TEST(TestPartialTailReuse, AnInvalidEnvironmentValueIsRejectedWithAClearMessage) {
    for (const char* value : {"2", "true", "on", "-1", "01", "1 "}) {
        try {
            CacheOrchestrator::parse_partial_tail_reuse(value);
            FAIL() << "'" << value << "' must be rejected";
        } catch (const ov::Exception& error) {
            const std::string message = error.what();
            EXPECT_NE(message.find("OV_GENAI_PARTIAL_TAIL_REUSE must be 0 or 1"), std::string::npos) << message;
            EXPECT_NE(message.find(std::string("'") + value + "'"), std::string::npos) << message;
        }
    }
}

TEST(TestPartialTailReuse, ADeviceHitLeavesOneTokenWithTheSwitchOnAndTheBlockSizeRemainderWithItOff) {
    for (const size_t num_layers : {size_t{1}, size_t{2}}) {
        for (const size_t prompt_len : {size_t{6}, size_t{5}, size_t{7}, size_t{9}}) {
            for (const bool partial : {false, true}) {
                SCOPED_TRACE("layers=" + std::to_string(num_layers) + " prompt=" + std::to_string(prompt_len) +
                             " partial=" + std::to_string(partial));
                BlockManager manager(16, true, kBs, num_layers);
                manager.set_partial_tail_reuse(partial);
                const auto prompt = iota_tokens(prompt_len);
                auto producer = run_prompt_and_first_token(manager, prompt, 1);

                auto consumer = make_group(prompt, 2);
                const uint64_t consumer_id = consumer->get_running_sequences().front()->get_id();
                ASSERT_TRUE(manager.restore_cached_blocks(consumer));
                const size_t full_blocks_tokens = prompt_len / kBs * kBs;
                if (partial) {
                    EXPECT_EQ(consumer->get_num_processed_tokens(), prompt_len - 1);
                    EXPECT_EQ(producer.first_token_copy_map.size(), 1u)
                        << "the first generated token continues in a copy of the block";
                    EXPECT_EQ(manager.get_block_table(consumer_id, 0).size(), (prompt_len + kBs - 1) / kBs);
                    EXPECT_EQ(manager.get_block_table(consumer_id, 0).back()->get_index(), producer.prompt_block_index);
                    EXPECT_NE(manager.get_block_table(producer.sequence->get_id(), 0).back()->get_index(),
                              producer.prompt_block_index);
                    for (size_t layer = 0; layer < num_layers; ++layer) {
                        EXPECT_EQ(manager.get_block_table(consumer_id, layer).back()->get_index(),
                                  producer.prompt_block_index);
                    }
                } else {
                    EXPECT_TRUE(producer.first_token_copy_map.empty());
                    // The partial block is lost once the first generated token went into it; a block-aligned prompt
                    // loses only its last token.
                    EXPECT_EQ(consumer->get_num_processed_tokens(),
                              prompt_len % kBs == 0 ? prompt_len - 1 : full_blocks_tokens);
                }
                manager.free_sequence(consumer_id);
                manager.free_sequence(producer.sequence->get_id());
            }
        }
    }
}

TEST(TestPartialTailReuse, ABlockAlignedPromptIsNotAffectedByTheSwitch) {
    for (const bool partial : {false, true}) {
        BlockManager manager(16, true, kBs, 2);
        manager.set_partial_tail_reuse(partial);
        const auto prompt = iota_tokens(8);
        auto producer = run_prompt_and_first_token(manager, prompt, 1);
        EXPECT_TRUE(producer.first_token_copy_map.empty());
        auto consumer = make_group(prompt, 2);
        ASSERT_TRUE(manager.restore_cached_blocks(consumer));
        EXPECT_EQ(consumer->get_num_processed_tokens(), 7u);
        manager.free_sequence(consumer->get_running_sequences().front()->get_id());
        manager.free_sequence(producer.sequence->get_id());
    }
}

// The last prompt token of a hit is recomputed in a copy of the registered tail block, so the registered block is never
// rewritten: every hit gets the same block, and the copy map names it as the source of the copy.
TEST(TestPartialTailReuse, TheLastPromptTokenOfEveryHitIsRecomputedInACopyOfTheRegisteredBlock) {
    BlockManager manager(16, true, kBs, 2);
    manager.set_partial_tail_reuse(true);
    const auto prompt = iota_tokens(6);
    auto producer = run_prompt_and_first_token(manager, prompt, 1);
    const size_t registered_block = static_cast<size_t>(producer.prompt_block_index);
    ASSERT_EQ(producer.first_token_copy_map.size(), 1u);
    EXPECT_EQ(producer.first_token_copy_map.begin()->first, registered_block);

    for (int round = 0; round < 4; ++round) {
        SCOPED_TRACE(round);
        auto consumer = make_group(prompt, 10 + round);
        const auto consumer_sequence = consumer->get_running_sequences().front();
        ASSERT_TRUE(manager.restore_cached_blocks(consumer));
        ASSERT_EQ(consumer->get_num_processed_tokens(), 5u);
        for (size_t layer = 0; layer < 2; ++layer) {
            EXPECT_EQ(manager.get_block_table(consumer_sequence->get_id(), layer).back()->get_index(),
                      producer.prompt_block_index)
                << "every hit restores the registered block";
        }

        manager.free_empty_physical_blocks(consumer);
        consumer->schedule_tokens(1);
        const auto copy_map = manager.append_slots(consumer);
        ASSERT_EQ(copy_map.size(), 1u) << "the recomputed token is written into a copy";
        EXPECT_EQ(copy_map.begin()->first, registered_block);
        ASSERT_EQ(copy_map.begin()->second.size(), 1u);
        const size_t copy_block = copy_map.begin()->second.front();
        EXPECT_NE(copy_block, registered_block);
        for (size_t layer = 0; layer < 2; ++layer) {
            EXPECT_EQ(manager.get_block_table(consumer_sequence->get_id(), layer).back()->get_index(),
                      static_cast<int>(copy_block));
            EXPECT_NE(manager.get_block_table(consumer_sequence->get_id(), layer).back()->get_index(),
                      producer.prompt_block_index);
        }
        consumer->finish_iteration();
        manager.publish_completed_blocks(consumer_sequence, 5, 6);
        consumer_sequence->append_token(99, 0.0f);
        consumer->schedule_tokens(1);
        EXPECT_TRUE(manager.append_slots(consumer).empty())
            << "the first generated token goes into the request's own copy";
        consumer->finish_iteration();
        manager.publish_completed_blocks(consumer_sequence, 6, 7);
        manager.free_sequence(consumer_sequence->get_id());
    }

    // After all the hits the registered block is still the one a new request restores.
    auto last = make_group(prompt, 99);
    ASSERT_TRUE(manager.restore_cached_blocks(last));
    EXPECT_EQ(last->get_num_processed_tokens(), 5u);
    EXPECT_EQ(manager.get_block_table(last->get_running_sequences().front()->get_id(), 0).back()->get_index(),
              producer.prompt_block_index);
    manager.free_sequence(last->get_running_sequences().front()->get_id());
    manager.free_sequence(producer.sequence->get_id());
}

TEST(TestPartialTailReuse, TheOffloadObserverIsToldAboutTheLastBlockOfThePromptOnlyWithTheSwitchOn) {
    for (const bool partial : {false, true}) {
        BlockManager manager(16, true, kBs, 1);
        manager.set_partial_tail_reuse(partial);
        RecordingObserver observer;
        manager.set_overwritten_block_observer(&observer);
        const auto prompt = iota_tokens(6);
        auto group = make_group(prompt, 1);
        auto sequence = group->get_running_sequences().front();
        group->schedule_tokens(prompt.size());
        manager.append_slots(group);
        group->finish_iteration();
        manager.publish_completed_blocks(sequence, 0, prompt.size());
        const size_t hash_full = sequence->get_hash(4, kBs);
        const size_t hash_tail = sequence->get_hash(6, kBs);
        EXPECT_EQ(observer.published.size(), partial ? 2u : 1u);
        ASSERT_GE(observer.published.size(), 1u);
        EXPECT_EQ(observer.published.front(), hash_full);
        if (partial) {
            EXPECT_EQ(observer.published.back(), hash_tail);
        }
        manager.free_sequence(sequence->get_id());
    }
}

TEST(TestPartialTailReuse, ASequenceWithItsOwnPublicationLimitKeepsTheOldBehaviour) {
    BlockManager manager(16, true, kBs, 1);
    manager.set_partial_tail_reuse(true);
    const auto prompt = iota_tokens(6);
    auto group = make_group(prompt, 1);
    auto sequence = group->get_running_sequences().front();
    sequence->set_prefix_cache_policy(prompt.size());
    group->schedule_tokens(prompt.size());
    manager.append_slots(group);
    group->finish_iteration();
    sequence->append_token(99, 0.0f);
    group->schedule_tokens(1);
    EXPECT_TRUE(manager.append_slots(group).empty());
    group->finish_iteration();
    manager.free_sequence(sequence->get_id());
}

TEST(TestPartialTailReuse, ARestoreFromASourceTakesTheLastPartialBlockAlongWithTheSwitchOn) {
    for (const bool partial : {false, true}) {
        SCOPED_TRACE(partial);
        const auto prompt = iota_tokens(6);
        // The hashes of the chain as the producer of the stored blocks gave them.
        auto reference = make_group(prompt, 1);
        const size_t hash_full = reference->get_running_sequences().front()->get_hash(4, kBs);
        const size_t hash_tail = reference->get_running_sequences().front()->get_hash(6, kBs);
        StoredSource source({hash_full, hash_tail});

        BlockManager manager(16, true, kBs, 1);
        manager.set_partial_tail_reuse(partial);
        auto group = make_group(prompt, 2);
        WarmupStats stats;
        const size_t restored =
            manager.warm_prefix_cache(group, source, std::numeric_limits<size_t>::max(), DevicePhaseGuard{}, &stats);
        EXPECT_EQ(restored, partial ? 2u : 1u);
        EXPECT_EQ(stats.store_hit_tokens, partial ? 6u : 4u);
        ASSERT_FALSE(source.probed_sizes.empty());
        EXPECT_EQ(source.probed_sizes.front(), partial ? 2u : 1u);
        ASSERT_TRUE(manager.restore_cached_blocks(group));
        EXPECT_EQ(group->get_num_processed_tokens(), partial ? 5u : 4u);
        manager.free_sequence(group->get_running_sequences().front()->get_id());
    }
}

TEST(TestPartialTailReuse, ACeilingBelowThePromptKeepsTheChainAsItWas) {
    const auto prompt = iota_tokens(6);
    auto reference = make_group(prompt, 1);
    const size_t hash_full = reference->get_running_sequences().front()->get_hash(4, kBs);
    const size_t hash_tail = reference->get_running_sequences().front()->get_hash(6, kBs);
    StoredSource source({hash_full, hash_tail});
    BlockManager manager(16, true, kBs, 1);
    manager.set_partial_tail_reuse(true);
    auto group = make_group(prompt, 2);
    WarmupStats stats;
    EXPECT_EQ(manager.warm_prefix_cache(group, source, 5, DevicePhaseGuard{}, &stats), 1u);
    EXPECT_EQ(stats.store_hit_tokens, 4u);
}

// A store holds full blocks and partial tail blocks under hashes of their own content, so a manager with the switch
// off, which asks only for full blocks, never gets a partially filled block from it.
TEST(TestPartialTailReuse, AStoredTailBlockIsNeverServedAsAFullBlock) {
    const auto prompt = iota_tokens(6);
    auto reference = make_group(prompt, 1);
    const size_t hash_full = reference->get_running_sequences().front()->get_hash(4, kBs);
    const size_t hash_tail = reference->get_running_sequences().front()->get_hash(6, kBs);
    EXPECT_NE(hash_full, hash_tail);
    // The same first four tokens followed by more tokens: the block that ends the longer prompt is a full block.
    auto longer = make_group(iota_tokens(8), 2);
    const auto longer_sequence = longer->get_running_sequences().front();
    EXPECT_EQ(longer_sequence->get_hash(4, kBs), hash_full);
    EXPECT_NE(longer_sequence->get_hash(8, kBs), hash_tail);

    StoredSource source({hash_tail});  // only the partial tail is stored
    BlockManager manager(16, true, kBs, 1);
    auto group = make_group(iota_tokens(8), 3);
    EXPECT_EQ(manager.warm_prefix_cache(group, source), 0u);
}

// The production restore goes through get_prefix_restore_plan / prepare_prefix_restore / apply (the orchestrator),
// which also records the restore releases of the sequence; the last block of the prompt has to be registered again
// after that path as well, with a cache that has no spare block (the dynamic cache of a long prompt is sized to the
// prompt plus the generated tokens).
TEST(TestPartialTailReuse, PreparedRestoreKeepsTheTailBlockRegisteredForTheNextRequestEvenWithATightCache) {
    // 11 blocks hold the prompt, the copy and the block of the 10th generated position: the tail is then evicted, as
    // any cached block.
    for (const size_t pool : {size_t{24}, size_t{12}}) {
        SCOPED_TRACE("pool=" + std::to_string(pool));
        BlockManager manager(static_cast<int>(pool), true, kBs, 2);
        manager.set_partial_tail_reuse(true);
        const auto prompt = iota_tokens(34);  // 8 full blocks + 2 tokens
        auto producer = run_prompt_and_first_token(manager, prompt, 1);
        manager.free_sequence(producer.sequence->get_id());
        for (int round = 0; round < 3; ++round) {
            SCOPED_TRACE(round);
            auto consumer = make_group(prompt, 10 + round);
            const auto consumer_sequence = consumer->get_running_sequences().front();
            const auto plan = manager.get_prefix_restore_plan(consumer);
            ASSERT_FALSE(plan.empty());
            EXPECT_EQ(plan.cache_token_position, prompt.size());
            auto prepared = manager.prepare_prefix_restore(consumer, plan);
            ASSERT_TRUE(prepared.has_value());
            prepared->apply();
            prepared.reset();
            consumer->update_processed_tokens_num(plan.processed_tokens);
            ASSERT_EQ(consumer->get_num_processed_tokens(), prompt.size() - 1);
            manager.free_empty_physical_blocks(consumer);

            consumer->schedule_tokens(1);
            manager.append_slots(consumer);
            consumer->finish_iteration();
            manager.publish_completed_blocks(consumer_sequence, prompt.size() - 1, prompt.size());
            for (int generated = 0; generated < 6; ++generated) {
                consumer_sequence->append_token(99, 0.0f);
                consumer->schedule_tokens(1);
                ASSERT_TRUE(manager.can_append_slots(consumer));
                manager.append_slots(consumer);
                consumer->finish_iteration();
                manager.publish_completed_blocks(consumer_sequence,
                                                 prompt.size() + generated,
                                                 prompt.size() + generated + 1);
            }
            manager.free_sequence(consumer_sequence->get_id());
        }
        // After all of it the whole prompt, partial block included, is still a device hit.
        auto last = make_group(prompt, 99);
        ASSERT_TRUE(manager.restore_cached_blocks(last));
        EXPECT_EQ(last->get_num_processed_tokens(), prompt.size() - 1);
        manager.free_sequence(last->get_running_sequences().front()->get_id());
    }
}

// A cache sized to the prompt plus the tokens to generate (what the dynamic cache of a long prompt is): the tail block
// of the prompt must survive the generation of a request that restored it, or the next request has to read it from the
// store again.
TEST(TestPartialTailReuse, TheTailBlockSurvivesAGenerationInATightCache) {
    for (const size_t extra_blocks : {size_t{0}, size_t{1}, size_t{2}, size_t{4}}) {
        SCOPED_TRACE("extra_blocks=" + std::to_string(extra_blocks));
        const auto prompt = iota_tokens(34);  // 9 blocks of 4, the last holds 2 tokens
        const size_t generated_tokens = 40;
        const size_t blocks_needed = (prompt.size() + generated_tokens + kBs - 1) / kBs;
        BlockManager manager(static_cast<int>(blocks_needed + extra_blocks), true, kBs, 2);
        manager.set_partial_tail_reuse(true);
        auto producer = run_prompt_and_first_token(manager, prompt, 1);
        for (size_t g = 1; g < generated_tokens; ++g) {
            producer.sequence->append_token(99, 0.0f);
            producer.group->schedule_tokens(1);
            ASSERT_TRUE(manager.can_append_slots(producer.group));
            manager.append_slots(producer.group);
            producer.group->finish_iteration();
            manager.publish_completed_blocks(producer.sequence, prompt.size() + g, prompt.size() + g + 1);
        }
        manager.free_sequence(producer.sequence->get_id());
        auto probe = make_group(prompt, 50);
        // The copy needs one block more than prompt + generation: with none, the tail is evicted like any cached block.
        const size_t expected_hit = extra_blocks >= 1 ? prompt.size() - 1 : prompt.size() / kBs * kBs;
        ASSERT_TRUE(manager.restore_cached_blocks(probe));
        EXPECT_EQ(probe->get_num_processed_tokens(), expected_hit);
        manager.free_sequence(probe->get_running_sequences().front()->get_id());

        for (int round = 0; round < 2; ++round) {
            SCOPED_TRACE(round);
            auto consumer = make_group(prompt, 60 + round);
            const auto consumer_sequence = consumer->get_running_sequences().front();
            const auto plan = manager.get_prefix_restore_plan(consumer);
            ASSERT_FALSE(plan.empty());
            auto prepared = manager.prepare_prefix_restore(consumer, plan);
            ASSERT_TRUE(prepared.has_value());
            prepared->apply();
            prepared.reset();
            consumer->update_processed_tokens_num(plan.processed_tokens);
            manager.free_empty_physical_blocks(consumer);
            consumer->schedule_tokens(1);
            manager.append_slots(consumer);
            consumer->finish_iteration();
            manager.publish_completed_blocks(consumer_sequence, prompt.size() - 1, prompt.size());
            for (size_t g = 0; g < generated_tokens; ++g) {
                consumer_sequence->append_token(99, 0.0f);
                consumer->schedule_tokens(1);
                ASSERT_TRUE(manager.can_append_slots(consumer)) << g;
                manager.append_slots(consumer);
                consumer->finish_iteration();
                manager.publish_completed_blocks(consumer_sequence, prompt.size() + g, prompt.size() + g + 1);
            }
            manager.free_sequence(consumer_sequence->get_id());
            auto next = make_group(prompt, 70 + round);
            ASSERT_TRUE(manager.restore_cached_blocks(next));
            EXPECT_EQ(next->get_num_processed_tokens(), expected_hit)
                << "the whole prompt, tail included, is a device hit again";
            manager.free_sequence(next->get_running_sequences().front()->get_id());
        }
    }
}
