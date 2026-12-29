// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// OV_GENAI_LA_DEVICE_CHECKPOINTS=<n>: a hybrid model keeps at most the newest n linear attention checkpoints of a
// running sequence in the device cache; the older ones are released to the allocator once the offload store has them,
// and a later prefix hit on one of them is served from the store.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "continuous_batching/cache/block_manager.hpp"
#include "continuous_batching/cache/cache_orchestrator.hpp"
#include "continuous_batching/cache/linear_attention_cache_manager.hpp"
#include "continuous_batching/cache/linear_attention_offload_cache.hpp"
#include "continuous_batching/cache/prefix_offload_hooks.hpp"
#include "continuous_batching/cache/store_registry.hpp"
#include "continuous_batching/scheduler.hpp"
#include "helper.hpp"
#include "openvino/genai/generation_config.hpp"
#include "openvino/runtime/core.hpp"
#include "scheduler_test_utils.hpp"
#include "sequence_group.hpp"
#include "store_test_utils.hpp"
#include "utils.hpp"

using namespace ov::genai;

namespace {

constexpr size_t kInterval = 4;  // tokens between two LA checkpoints in these tests

/// Sets OV_GENAI_LA_DEVICE_CHECKPOINTS (nullptr = unset) for the lifetime of the object.
class ScopedLimitEnv {
public:
    explicit ScopedLimitEnv(const char* value) {
        if (const char* previous = std::getenv(CacheOrchestrator::LA_DEVICE_CHECKPOINTS_ENV)) {
            m_previous = previous;
        }
        set(value);
    }

    ~ScopedLimitEnv() {
        set(m_previous ? m_previous->c_str() : nullptr);
    }

private:
    static void set(const char* value) {
#ifdef _WIN32
        _putenv_s(CacheOrchestrator::LA_DEVICE_CHECKPOINTS_ENV, value ? value : "");
#else
        if (value) {
            setenv(CacheOrchestrator::LA_DEVICE_CHECKPOINTS_ENV, value, 1);
        } else {
            unsetenv(CacheOrchestrator::LA_DEVICE_CHECKPOINTS_ENV);
        }
#endif
    }

    std::optional<std::string> m_previous;
};

/// A hybrid orchestrator made by CacheOrchestrator::create, with the cache offload on a file store when @p offload is
/// set.
std::shared_ptr<CacheOrchestrator> create_hybrid_orchestrator(SchedulerConfig& config,
                                                              bool offload,
                                                              size_t num_la_blocks = 8) {
    ov::Core core;
    ov::InferRequest request =
        core.compile_model(get_dummy_hybrid_model(core, /*kv_num_layers=*/1, /*la_num_layers=*/1))
            .create_infer_request();
    config.max_num_batched_tokens = 16;
    config.num_kv_blocks = 8;
    config.num_linear_attention_blocks = num_la_blocks;
    config.cache_interval_multiplier = 1;
    if (offload) {
        config.cache_offload = CacheOffloadConfig{};
        config.cache_offload->ssd_cache_capacity_gb = 1.0 / 1024;
        config.cache_offload->kv_cache_dir = std::filesystem::temp_directory_path().string();
    }
    return CacheOrchestrator::create(request, config, [](const std::string&, size_t) {
        return std::numeric_limits<size_t>::max();
    });
}

size_t la_limit_of(CacheOrchestrator& orchestrator) {
    return orchestrator.get_block_manager(CacheType::LINEAR_ATTENTION_CACHE).get_device_checkpoint_limit();
}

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

/// An observer that records what the block manager tells it and lets a test decide whether a store is "done".
struct CheckpointObserver : IOverwrittenBlockObserver {
    void on_blocks_overwritten(size_t hash, const BlocksPerLayer&) override {
        overwritten.push_back(hash);
    }
    void on_blocks_published(size_t hash, const BlocksPerLayer&) override {
        published.push_back(hash);
    }
    bool can_release_block(size_t) override {
        ++release_asked;
        return allow_release;
    }
    void retry_store(size_t hash, const BlocksPerLayer&) override {
        retried.push_back(hash);
    }
    bool allow_release = true;
    size_t release_asked = 0;
    std::vector<size_t> overwritten, published, retried;
};

/// One forward pass the way the pipeline runs it: schedule + append_slots, the pass (`on_forward`), then publish +
/// advance.
template <typename OnForward>
void run_step(BlockManager& manager, const SequenceGroup::Ptr& group, size_t tokens, OnForward on_forward) {
    const auto sequence = group->get_running_sequences().front();
    const size_t before = group->get_num_processed_tokens();
    group->schedule_tokens(tokens);
    manager.append_slots(group);
    group->finish_iteration();
    const size_t after = group->get_num_processed_tokens();
    on_forward(before, after);
    manager.publish_completed_blocks(sequence, before, after);
    manager.advance_linear_attention_live_state(sequence->get_id(), after);
}

void run_step(BlockManager& manager, const SequenceGroup::Ptr& group, size_t tokens) {
    run_step(manager, group, tokens, [](size_t, size_t) {});
}

BlockManager make_la_manager(size_t blocks) {
    return BlockManager(blocks,
                        /*enable_prefix_caching=*/true,
                        kInterval,
                        /*num_layers=*/1,
                        /*fixed_blocks_per_sequence=*/0,
                        /*restore_latest_prefix_block_only=*/true);
}

size_t table_size(BlockManager& manager, uint64_t seq_id) {
    return manager.get_block_table(seq_id, 0).size();
}

/// Owns a real CPU LinearAttentionCacheManager (the state tensors) with an offload tier on a file store, like
/// linear_attention_offload_cache.cpp.
constexpr size_t kLaLayers = 2;
struct LaStoreFixture {
    ov::Core core;
    ov::InferRequest request;
    std::shared_ptr<LinearAttentionCacheManager> cache_manager;
    std::unique_ptr<LinearAttentionOffloadCache> tier;

    LaStoreFixture(size_t device_blocks, size_t store_slots, bool write_through) {
        request =
            core.compile_model(get_dummy_hybrid_model(core, /*kv_num_layers=*/0, kLaLayers)).create_infer_request();
        cache_manager = std::make_shared<LinearAttentionCacheManager>(request);
        cache_manager->allocate_cache_if_needed(device_blocks);
        OffloadSettings config;
        config.kv_cache_dir = std::filesystem::temp_directory_path().string();
        config.capacity_bytes = cache_manager->get_block_layout().get_slot_size() * store_slots;
        auto store = open_kv_cache_store(cache_manager->get_block_layout(), config, "CPU", "kv");
        tier = std::make_unique<LinearAttentionOffloadCache>(*cache_manager, std::move(store), /*max_queued_stores=*/8);
        tier->set_store_completed_blocks(write_through);
    }

    std::vector<uint8_t> pattern(uint8_t seed) const {
        std::vector<uint8_t> data(cache_manager->get_block_layout().get_slot_size());
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = static_cast<uint8_t>(seed + i);
        }
        return data;
    }
    void fill(size_t block, uint8_t seed) {
        cache_manager->write_block(block, pattern(seed));
    }
};

/// The checkpoint number (1-based) behind the row at logical position `position` is position + 1; its device content is
/// this pattern.
uint8_t seed_of(size_t position) {
    return static_cast<uint8_t>(position + 10);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------------------
// the switch
// ---------------------------------------------------------------------------------------------------------------------------------

TEST(TestLinearAttentionDeviceCheckpoints, TheEnvironmentIsOffByDefaultAndReadAsANonNegativeInteger) {
    {
        ScopedLimitEnv env(nullptr);
        EXPECT_EQ(CacheOrchestrator::read_la_device_checkpoints_env(), 0u);
    }
    {
        ScopedLimitEnv env("");
        EXPECT_EQ(CacheOrchestrator::read_la_device_checkpoints_env(), 0u);
    }
    {
        ScopedLimitEnv env("0");
        EXPECT_EQ(CacheOrchestrator::read_la_device_checkpoints_env(), 0u);
    }
    {
        ScopedLimitEnv env("3");
        EXPECT_EQ(CacheOrchestrator::read_la_device_checkpoints_env(), 3u);
    }
}

TEST(TestLinearAttentionDeviceCheckpoints, AnInvalidValueIsRejectedWithAClearMessage) {
    for (const char* value : {"-1", "two", "2x", "1.5", " 2", "99999999999999999999"}) {
        ScopedLimitEnv env(value);
        try {
            CacheOrchestrator::read_la_device_checkpoints_env();
            FAIL() << "value '" << value << "' was accepted";
        } catch (const ov::Exception& error) {
            EXPECT_NE(std::string(error.what()).find("OV_GENAI_LA_DEVICE_CHECKPOINTS must be a non-negative integer"),
                      std::string::npos)
                << error.what();
        }
    }
    // create() reads the variable, so a pipeline is never built with a value that would be silently ignored
    SchedulerConfig config;
    config.enable_prefix_caching = true;
    ScopedLimitEnv env("-3");
    try {
        create_hybrid_orchestrator(config, /*offload=*/true);
        FAIL() << "create() accepted an invalid value";
    } catch (const ov::Exception& error) {
        EXPECT_NE(std::string(error.what()).find("OV_GENAI_LA_DEVICE_CHECKPOINTS"), std::string::npos) << error.what();
    }
}

TEST(TestLinearAttentionDeviceCheckpoints, CreateAppliesTheEnvironmentOnceWhenOffloadAndPrefixCachingAreOn) {
    SchedulerConfig config;
    config.enable_prefix_caching = true;
    std::shared_ptr<CacheOrchestrator> orchestrator;
    {
        ScopedLimitEnv env("2");
        orchestrator = create_hybrid_orchestrator(config, /*offload=*/true);
    }
    // the variable is unset again, the limit stays: it is read when the orchestrator is created
    EXPECT_EQ(la_limit_of(*orchestrator), 2u);

    SchedulerConfig off_config;
    off_config.enable_prefix_caching = true;
    ScopedLimitEnv unset(nullptr);
    EXPECT_EQ(la_limit_of(*create_hybrid_orchestrator(off_config, /*offload=*/true)), 0u);
}

TEST(TestLinearAttentionDeviceCheckpoints, ARequestedLimitWithoutAnOffloadTierChangesNothing) {
    SchedulerConfig config;
    config.enable_prefix_caching = true;
    ScopedLimitEnv env("2");
    auto orchestrator = create_hybrid_orchestrator(config, /*offload=*/false);
    EXPECT_EQ(la_limit_of(*orchestrator), 0u);
    orchestrator->configure_la_device_checkpoints(config, kInterval, 2);
    EXPECT_EQ(la_limit_of(*orchestrator), 0u);
}

TEST(TestLinearAttentionDeviceCheckpoints, ARequestedLimitWithoutPrefixCachingOrAHybridModelChangesNothing) {
    // a cache offload needs prefix caching (SchedulerConfig::validate), so the orchestrator is created with it and the
    // limit is then requested for a configuration without it
    ScopedLimitEnv unset(nullptr);
    SchedulerConfig config;
    config.enable_prefix_caching = true;
    auto orchestrator = create_hybrid_orchestrator(config, /*offload=*/true);
    ASSERT_EQ(la_limit_of(*orchestrator), 0u);
    SchedulerConfig no_prefix_config = config;
    no_prefix_config.enable_prefix_caching = false;
    orchestrator->configure_la_device_checkpoints(no_prefix_config, kInterval, 2);
    EXPECT_EQ(la_limit_of(*orchestrator), 0u);

    // a model without linear attention layers has no manager to limit
    ov::Core core;
    ov::InferRequest request = core.compile_model(get_dummy_model(core, 2)).create_infer_request();
    SchedulerConfig kv_config;
    kv_config.num_kv_blocks = 8;
    kv_config.enable_prefix_caching = true;
    kv_config.cache_offload = CacheOffloadConfig{};
    kv_config.cache_offload->ssd_cache_capacity_gb = 1.0 / 1024;
    kv_config.cache_offload->kv_cache_dir = std::filesystem::temp_directory_path().string();
    std::shared_ptr<CacheOrchestrator> kv_only;
    EXPECT_NO_THROW(kv_only = CacheOrchestrator::create(request, kv_config, [](const std::string&, size_t) {
                        return std::numeric_limits<size_t>::max();
                    }));
    ASSERT_NE(kv_only, nullptr);
    EXPECT_NO_THROW(kv_only->configure_la_device_checkpoints(kv_config, kInterval, 2));
}

TEST(TestLinearAttentionDeviceCheckpoints, AConfiguredLimitSizesThePoolByTheChunkOfTheScheduler) {
    SchedulerConfig config;
    config.enable_prefix_caching = true;
    ScopedLimitEnv unset(nullptr);
    // no explicit ceiling for the pool: it grows to what the sequences need
    auto orchestrator = create_hybrid_orchestrator(config, /*offload=*/true, /*num_la_blocks=*/0);
    ASSERT_EQ(la_limit_of(*orchestrator), 0u);
    auto& manager = orchestrator->get_block_manager(CacheType::LINEAR_ATTENTION_CACHE);
    const size_t interval = manager.get_block_size();
    const size_t before = manager.get_total_block_count();
    config.max_num_batched_tokens = 4 * interval;
    config.max_num_seqs = 1;
    orchestrator->configure_la_device_checkpoints(config, interval, 2);
    EXPECT_EQ(la_limit_of(*orchestrator), 2u);
    manager.ensure_sequence_token_capacity({{interval * 1000, 1}});
    // 2 kept + 4 rows of a chunk + 2 margin + 1 sequence, not one row per interval of the prompt
    EXPECT_EQ(manager.get_total_block_count(), std::max<size_t>(before, 2 + 4 + 2 + 1));
}

// ---------------------------------------------------------------------------------------------------------------------------------
// the block table of a running sequence
// ---------------------------------------------------------------------------------------------------------------------------------

TEST(TestLinearAttentionDeviceCheckpoints, WithTheSwitchOffEveryCheckpointStaysInTheBlockTable) {
    auto manager = make_la_manager(16);
    CheckpointObserver observer;
    manager.set_overwritten_block_observer(&observer);
    auto group = make_group(iota_tokens(40), 1);
    const uint64_t id = group->get_running_sequences().front()->get_id();
    for (size_t step = 0; step < 5; ++step) {
        run_step(manager, group, 2 * kInterval);
    }
    EXPECT_EQ(table_size(manager, id), 10u);
    EXPECT_EQ(manager.get_block_table_logical_start(id), 0u);
    EXPECT_EQ(manager.get_num_checkpoints_released(), 0u);
    EXPECT_EQ(observer.release_asked, 0u);
    manager.set_overwritten_block_observer(nullptr);
    manager.free_sequence(id);
}

TEST(TestLinearAttentionDeviceCheckpoints, ALimitKeepsTheNewestRowsMovesTheLogicalStartAndBoundsThePool) {
    for (const size_t limit : {size_t{1}, size_t{2}, size_t{3}}) {
        // 6 rows are enough for 20 checkpoints: `limit` rows kept + 2 rows of a pass + the one being written
        auto manager = make_la_manager(6);
        manager.set_device_checkpoint_limit(limit);
        CheckpointObserver observer;
        manager.set_overwritten_block_observer(&observer);
        auto group = make_group(iota_tokens(80), 2);
        const uint64_t id = group->get_running_sequences().front()->get_id();
        size_t max_in_use = 0;
        for (size_t step = 0; step < 10; ++step) {
            run_step(manager, group, 2 * kInterval);
            const size_t checkpoints = 2 * (step + 1);
            EXPECT_EQ(table_size(manager, id), std::min(limit, checkpoints)) << "limit " << limit << " step " << step;
            EXPECT_EQ(manager.get_block_table_logical_start(id), checkpoints - std::min(limit, checkpoints));
            // the live row is the newest one, and it is reachable by its logical position
            const auto& live = manager.get_linear_attention_live_state(id);
            ASSERT_EQ(live.rows.size(), 1u);
            EXPECT_EQ(live.rows.front(), manager.get_block_table(id, 0).back());
            EXPECT_EQ(manager.get_block_at_logical_position(id, 0, checkpoints - 1), live.rows.front());
            EXPECT_EQ(live.endpoint, checkpoints * kInterval);
            max_in_use = std::max(max_in_use, manager.get_num_blocks_in_use());
        }
        EXPECT_LE(max_in_use, limit + 2 + 1) << "limit " << limit;
        EXPECT_EQ(manager.get_num_checkpoints_released(), 20u - limit);
        EXPECT_EQ(manager.get_num_checkpoint_releases_refused(), 0u);
        manager.set_overwritten_block_observer(nullptr);
        manager.free_sequence(id);
        EXPECT_EQ(manager.get_num_blocks_in_use(), 0u);  // no row leaked
    }
}

TEST(TestLinearAttentionDeviceCheckpoints, ARowTheStoreHasNotTakenYetStaysAndIsReleasedWhenItHas) {
    auto manager = make_la_manager(16);
    manager.set_device_checkpoint_limit(1);
    CheckpointObserver observer;
    observer.allow_release = false;
    manager.set_overwritten_block_observer(&observer);
    auto group = make_group(iota_tokens(40), 3);
    const uint64_t id = group->get_running_sequences().front()->get_id();
    for (size_t step = 0; step < 3; ++step) {
        run_step(manager, group, 2 * kInterval);
    }
    EXPECT_EQ(table_size(manager, id), 6u);  // nothing released: the write of the oldest row is not done
    EXPECT_GT(manager.get_num_checkpoint_releases_refused(), 0u);
    EXPECT_FALSE(observer.retried.empty());  // the manager offers the row to the store again
    observer.allow_release = true;
    run_step(manager, group, 2 * kInterval);
    EXPECT_EQ(table_size(manager, id), 1u);
    EXPECT_EQ(manager.get_block_table_logical_start(id), 7u);
    manager.set_overwritten_block_observer(nullptr);
    manager.free_sequence(id);
    EXPECT_EQ(manager.get_num_blocks_in_use(), 0u);
}

TEST(TestLinearAttentionDeviceCheckpoints, ARowSharedWithAnotherSequenceOnlyLosesTheReferenceOfTheOneThatReleasesIt) {
    auto manager = make_la_manager(16);
    CheckpointObserver observer;
    manager.set_overwritten_block_observer(&observer);
    auto producer = make_group(iota_tokens(24), 4);
    const uint64_t producer_id = producer->get_running_sequences().front()->get_id();
    for (size_t step = 0; step < 3; ++step) {
        run_step(manager, producer, 2 * kInterval);  // 6 checkpoints, all kept (switch off)
    }
    const auto shared = manager.get_block_table(producer_id, 0).at(1);  // checkpoint 2
    ASSERT_EQ(shared->get_references_count(), 1);
    // a second sequence of the same prompt takes the rows over from the device cache (fork)
    auto child_group = make_group(iota_tokens(24), 5);
    const auto child = child_group->get_running_sequences().front();
    manager.fork_sequence(producer_id, child->get_id());
    EXPECT_EQ(shared->get_references_count(), 2);
    // now the limit is turned on for the producer: its next step releases rows, the child still holds them
    manager.set_device_checkpoint_limit(1);
    producer->get_running_sequences().front()->append_token(7, 0.0f);
    run_step(manager, producer, 1);
    EXPECT_EQ(table_size(manager, producer_id), 1u);
    EXPECT_EQ(shared->get_references_count(), 1);         // the child's reference is left
    EXPECT_EQ(table_size(manager, child->get_id()), 6u);  // the child's table is intact
    EXPECT_EQ(manager.get_block_table(child->get_id(), 0).at(1), shared);
    manager.set_overwritten_block_observer(nullptr);
    manager.free_sequence(producer_id);
    manager.free_sequence(child->get_id());
    EXPECT_EQ(manager.get_num_blocks_in_use(), 0u);
}

TEST(TestLinearAttentionDeviceCheckpoints, DecodeAfterThePromptKeepsTheLiveRowAndCopiesItBeforeTheFirstWrite) {
    auto manager = make_la_manager(8);
    manager.set_device_checkpoint_limit(2);
    CheckpointObserver observer;
    manager.set_overwritten_block_observer(&observer);
    auto group = make_group(iota_tokens(18), 6);  // 4 full intervals + 2 tokens
    const auto sequence = group->get_running_sequences().front();
    const uint64_t id = sequence->get_id();
    run_step(manager, group, 18);
    EXPECT_EQ(table_size(manager, id), 2u);
    for (int token = 100; token < 108; ++token) {
        sequence->append_token(token, 0.0f);
        run_step(manager, group, 1);
        const auto& live = manager.get_linear_attention_live_state(id);
        EXPECT_EQ(live.rows.front(), manager.get_block_table(id, 0).back());
        EXPECT_LE(table_size(manager, id), 3u);
    }
    manager.set_overwritten_block_observer(nullptr);
    manager.free_sequence(id);
    EXPECT_EQ(manager.get_num_blocks_in_use(), 0u);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// pool sizing
// ---------------------------------------------------------------------------------------------------------------------------------

TEST(TestLinearAttentionDeviceCheckpoints, ASequenceIsSizedByTheLimitPlusTheRowsOfOnePassNotByThePromptLength) {
    auto off = make_la_manager(0);
    off.ensure_sequence_token_capacity({{kInterval * 100, 1}});
    EXPECT_EQ(off.get_total_block_count(), 100u);

    auto on = make_la_manager(0);
    on.set_device_checkpoint_limit(2, /*headroom_rows=*/5);
    on.ensure_sequence_token_capacity({{kInterval * 100, 1}});
    EXPECT_EQ(on.get_total_block_count(), 7u);
    on.ensure_sequence_token_capacity({{kInterval * 3, 1}});  // a short prompt is sized by itself
    EXPECT_EQ(on.get_total_block_count(), 7u);

    auto unknown_headroom = make_la_manager(0);
    unknown_headroom.set_device_checkpoint_limit(2);  // chunk not bounded: sized for the whole prompt
    unknown_headroom.ensure_sequence_token_capacity({{kInterval * 100, 1}});
    EXPECT_EQ(unknown_headroom.get_total_block_count(), 100u);
}

TEST(TestLinearAttentionDeviceCheckpoints, TheCacheIsNotGrownByAStepWhileTheRowsOfAPassAreFree) {
    auto off = make_la_manager(4);
    EXPECT_TRUE(off.grow_capacity_by_tokens(kInterval * 2));
    EXPECT_EQ(off.get_total_block_count(), 6u);

    auto on = make_la_manager(4);
    on.set_device_checkpoint_limit(1, /*headroom_rows=*/3);
    EXPECT_FALSE(on.grow_capacity_by_tokens(kInterval * 2));  // 4 free rows >= 3
    EXPECT_EQ(on.get_total_block_count(), 4u);
    auto group = make_group(iota_tokens(12), 7);
    run_step(on, group, 12);  // 3 rows taken, 1 free < 3
    EXPECT_TRUE(on.grow_capacity_by_tokens(kInterval * 2));
    EXPECT_EQ(on.get_total_block_count(), 6u);
    on.free_sequence(group->get_running_sequences().front()->get_id());
}

TEST(TestLinearAttentionDeviceCheckpoints, TheLimitNeedsALatestOnlyManager) {
    BlockManager kv_manager(4, true, kInterval, 1);
    EXPECT_THROW(kv_manager.set_device_checkpoint_limit(1), ov::Exception);
    EXPECT_NO_THROW(kv_manager.set_device_checkpoint_limit(0));
}

// ---------------------------------------------------------------------------------------------------------------------------------
// with the real offload tier: no write lost, and the right checkpoint comes back from the store
// ---------------------------------------------------------------------------------------------------------------------------------

namespace {

/// Prefills `checkpoints` intervals of `tokens` in passes of `per_pass` intervals; the "forward pass" puts the pattern
/// of each checkpoint into its row. Flushes the tier after every pass so that its writer queue never drops a block.
void prefill_with_patterns(BlockManager& manager,
                           LaStoreFixture& fixture,
                           const SequenceGroup::Ptr& group,
                           size_t checkpoints,
                           size_t per_pass) {
    for (size_t done = 0; done < checkpoints; done += per_pass) {
        run_step(manager, group, per_pass * kInterval, [&](size_t before, size_t after) {
            const uint64_t id = group->get_running_sequences().front()->get_id();
            for (size_t position = before / kInterval; position < after / kInterval; ++position) {
                fixture.fill(static_cast<size_t>(manager.get_block_at_logical_position(id, 0, position)->get_index()),
                             seed_of(position));
            }
        });
        fixture.tier->flush();
    }
}

}  // namespace

TEST(TestLinearAttentionDeviceCheckpoints,
     EveryCheckpointOfALongPromptIsInTheStoreWithItsOwnContentAlthoughTheDeviceKeepsOne) {
    constexpr size_t kCheckpoints = 12;
    LaStoreFixture fixture(/*device_blocks=*/4, /*store_slots=*/16, /*write_through=*/true);
    auto manager = make_la_manager(4);
    manager.set_device_checkpoint_limit(1);
    manager.set_overwritten_block_observer(fixture.tier.get());
    auto group = make_group(iota_tokens(kCheckpoints * kInterval), 8);
    const auto sequence = group->get_running_sequences().front();
    prefill_with_patterns(manager, fixture, group, kCheckpoints, 2);

    EXPECT_EQ(table_size(manager, sequence->get_id()), 1u);
    EXPECT_EQ(manager.get_num_checkpoint_releases_refused(), 0u);
    std::vector<size_t> hashes;
    for (size_t position = 0; position < kCheckpoints; ++position) {
        hashes.push_back(sequence->get_hash((position + 1) * kInterval, kInterval));
    }
    EXPECT_EQ(fixture.tier->probe(hashes), std::vector<bool>(kCheckpoints, true));  // no write lost
    for (size_t position = 0; position < kCheckpoints; ++position) {
        std::vector<uint8_t> stored;
        ASSERT_TRUE(fixture.tier->read(hashes[position], stored)) << "checkpoint " << position + 1;
        EXPECT_EQ(stored, fixture.pattern(seed_of(position))) << "checkpoint " << position + 1;
    }
    EXPECT_EQ(fixture.tier->get_statistics().num_failed, 0u);
    EXPECT_EQ(fixture.tier->get_statistics().num_dropped_no_buffer, 0u);

    manager.set_overwritten_block_observer(nullptr);
    manager.free_sequence(sequence->get_id());
}

TEST(TestLinearAttentionDeviceCheckpoints,
     ARequestThatSharesTheFirstHalfOfAPromptRestoresTheMatchingOldCheckpointFromTheStore) {
    constexpr size_t kCheckpoints = 12;
    constexpr size_t kShared = 6;
    LaStoreFixture fixture(4, 16, true);
    auto manager = make_la_manager(4);
    manager.set_device_checkpoint_limit(1);
    manager.set_overwritten_block_observer(fixture.tier.get());
    auto first = make_group(iota_tokens(kCheckpoints * kInterval), 9);
    const uint64_t first_id = first->get_running_sequences().front()->get_id();
    prefill_with_patterns(manager, fixture, first, kCheckpoints, 2);
    manager.free_sequence(first_id);
    fixture.tier->flush();

    // the second prompt equals the first for kShared intervals, then differs
    std::vector<int64_t> tokens = iota_tokens(kShared * kInterval);
    for (size_t i = 0; i < 6 * kInterval + 2; ++i) {
        tokens.push_back(1000 + static_cast<int64_t>(i));
    }
    auto second = make_group(tokens, 10);
    const uint64_t second_id = second->get_running_sequences().front()->get_id();

    // the checkpoint of token 24 is not in the device cache any more (the pool holds 4 rows and 12 were written)
    WarmupStats stats;
    const size_t warmed =
        manager.warm_prefix_cache(second, *fixture.tier, std::numeric_limits<size_t>::max(), {}, &stats);
    EXPECT_EQ(warmed, 1u);
    EXPECT_EQ(stats.store_hit_tokens, kShared * kInterval);
    EXPECT_EQ(stats.device_hit_tokens, 0u);
    ASSERT_TRUE(manager.restore_cached_blocks(second));
    EXPECT_EQ(second->get_num_processed_tokens(), kShared * kInterval);
    const size_t row = static_cast<size_t>(manager.get_block_table(second_id, 0).back()->get_index());
    EXPECT_EQ(fixture.cache_manager->read_block(row), fixture.pattern(seed_of(kShared - 1)));  // checkpoint 6, not 12
    EXPECT_EQ(manager.get_linear_attention_live_state(second_id).endpoint, kShared * kInterval);

    // and the request goes on from there under the same limit
    for (size_t step = 0; step < 3; ++step) {
        run_step(manager, second, 2 * kInterval);
        EXPECT_LE(table_size(manager, second_id), 1u);
    }
    manager.set_overwritten_block_observer(nullptr);
    manager.free_sequence(second_id);
    EXPECT_EQ(manager.get_num_blocks_in_use(), 0u);
}

TEST(TestLinearAttentionDeviceCheckpoints, TheNewestCheckpointOfTheSamePromptIsStillAHitInTheDeviceCache) {
    constexpr size_t kCheckpoints = 12;
    LaStoreFixture fixture(4, 16, true);
    auto manager = make_la_manager(4);
    manager.set_device_checkpoint_limit(1);
    manager.set_overwritten_block_observer(fixture.tier.get());
    auto first = make_group(iota_tokens(kCheckpoints * kInterval), 11);
    prefill_with_patterns(manager, fixture, first, kCheckpoints, 2);
    manager.free_sequence(first->get_running_sequences().front()->get_id());

    auto again = make_group(iota_tokens(kCheckpoints * kInterval + 2), 12);
    WarmupStats stats;
    manager.warm_prefix_cache(again, *fixture.tier, std::numeric_limits<size_t>::max(), {}, &stats);
    EXPECT_EQ(stats.store_hit_tokens, 0u);
    EXPECT_EQ(stats.device_hit_tokens, kCheckpoints * kInterval);
    ASSERT_TRUE(manager.restore_cached_blocks(again));
    EXPECT_EQ(again->get_num_processed_tokens(), kCheckpoints * kInterval);
    manager.set_overwritten_block_observer(nullptr);
    manager.free_sequence(again->get_running_sequences().front()->get_id());
}

TEST(TestLinearAttentionDeviceCheckpoints,
     WithAWriteThroughStoreARowLeavesItsSequenceOnlyWhenItsContentIsQueuedOrStored) {
    LaStoreFixture write_through(4, 4, /*write_through=*/true);
    EXPECT_FALSE(write_through.tier->can_release_block(12345));  // unknown content: not yet
    auto block = BlocksPerLayer{std::make_shared<CacheBlock>(0)};
    write_through.fill(0, 5);
    write_through.tier->on_blocks_published(12345, block);
    EXPECT_TRUE(write_through.tier->can_release_block(12345));  // queued
    write_through.tier->flush();
    EXPECT_TRUE(write_through.tier->can_release_block(12345));  // stored

    LaStoreFixture on_evict(4, 4, /*write_through=*/false);
    EXPECT_TRUE(on_evict.tier->can_release_block(777));  // the overwrite path stores it later
}
