// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "continuous_batching/cache/block_manager.hpp"
#include "continuous_batching/cache/kv_cache_manager.hpp"
#include "continuous_batching/cache/kv_cache_offload_cache.hpp"
#include "continuous_batching/cache/store_registry.hpp"
#include "helper.hpp"
#include "openvino/runtime/core.hpp"
#include "sequence_group.hpp"
#include "utils.hpp"

using namespace ov::genai;

namespace {

constexpr size_t kNumDecoderLayers = 2;

/// A CPU KV cache of a dummy model with a given number of physical blocks.
struct BatchedRestoreFixture {
    ov::Core core;
    ov::InferRequest request;
    std::shared_ptr<KVCacheManager> cache_manager;

    explicit BatchedRestoreFixture(size_t num_blocks) {
        request = core.compile_model(get_dummy_model(core, kNumDecoderLayers)).create_infer_request();
        cache_manager = std::make_shared<KVCacheManager>(request);
        cache_manager->allocate_cache_if_needed(num_blocks);
    }

    size_t slot_size() const {
        return cache_manager->get_block_layout().get_slot_size();
    }

    std::vector<uint8_t> pattern(uint8_t seed) const {
        std::vector<uint8_t> data(slot_size());
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = static_cast<uint8_t>(seed + i * 7);
        }
        return data;
    }

    std::vector<uint8_t> fill_block(size_t block_id, uint8_t seed) {
        auto data = pattern(seed);
        cache_manager->write_block(block_id, data);
        return data;
    }
};

std::unique_ptr<KVCacheOffloadCache> make_offload_cache(BatchedRestoreFixture& fixture, size_t num_slots) {
    OffloadSettings settings;
    settings.kv_cache_dir = std::filesystem::temp_directory_path().string();
    settings.capacity_bytes = fixture.slot_size() * num_slots;
    auto store = open_kv_cache_store(fixture.cache_manager->get_block_layout(), settings, "CPU", "kv");
    return std::make_unique<KVCacheOffloadCache>(*fixture.cache_manager, std::move(store), /*max_queued_stores=*/8);
}

BlocksPerLayer make_block_set(int physical_block_id) {
    return BlocksPerLayer{std::make_shared<CacheBlock>(physical_block_id)};
}

void store_block(KVCacheOffloadCache& cache, size_t hash, size_t block_index) {
    cache.on_blocks_overwritten(hash, make_block_set(static_cast<int>(block_index)));
    cache.flush();
}

SequenceGroup::Ptr make_group(const std::vector<int64_t>& tokens, uint64_t request_id) {
    return std::make_shared<SequenceGroup>(
        request_id,
        ov::Tensor(ov::element::i64, {tokens.size()}, const_cast<int64_t*>(tokens.data())),
        utils::get_greedy_config());
}

std::vector<int64_t> make_tokens(size_t count) {
    std::vector<int64_t> tokens(count);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<int64_t>(i + 1);
    }
    return tokens;
}

}  // namespace

TEST(TestKVCacheBatchedRestore, WriteBlocksGivesTheSameBytesAsWriteBlockForUnorderedBlocksWithGaps) {
    constexpr size_t num_blocks = 10;
    BatchedRestoreFixture batched(num_blocks);
    BatchedRestoreFixture single(num_blocks);
    for (size_t block = 0; block < num_blocks; ++block) {
        batched.fill_block(block, /*seed=*/0);
        single.fill_block(block, /*seed=*/0);
    }

    // Two runs (1-3, 7-8) and a lone block (5), in no particular order.
    const std::vector<size_t> targets = {7, 2, 5, 1, 8, 3};
    std::vector<std::pair<size_t, std::vector<uint8_t>>> blocks;
    for (const size_t block : targets) {
        auto data = batched.pattern(static_cast<uint8_t>(block * 11 + 1));
        single.cache_manager->write_block(block, data);
        blocks.emplace_back(block, std::move(data));
    }
    batched.cache_manager->write_blocks(blocks);

    for (size_t block = 0; block < num_blocks; ++block) {
        EXPECT_EQ(batched.cache_manager->read_block(block), single.cache_manager->read_block(block))
            << "block " << block;
    }
    // write_blocks() sorts the caller's vector by physical block.
    for (size_t i = 1; i < blocks.size(); ++i) {
        EXPECT_LT(blocks[i - 1].first, blocks[i].first);
    }
}

TEST(TestKVCacheBatchedRestore, WriteBlocksRejectsABlockOfTheWrongSizeOrOutOfRange) {
    BatchedRestoreFixture fixture(4);
    std::vector<std::pair<size_t, std::vector<uint8_t>>> short_block;
    short_block.emplace_back(1, std::vector<uint8_t>(fixture.slot_size() - 1));
    EXPECT_THROW(fixture.cache_manager->write_blocks(short_block), ov::Exception);

    std::vector<std::pair<size_t, std::vector<uint8_t>>> out_of_range;
    out_of_range.emplace_back(4, fixture.pattern(1));
    EXPECT_THROW(fixture.cache_manager->write_blocks(out_of_range), ov::Exception);
}

TEST(TestKVCacheBatchedRestore, ALoadReachesTheDeviceCacheOnlyAtTheFlushAndIsCountedThere) {
    BatchedRestoreFixture fixture(4);
    auto offload_cache = make_offload_cache(fixture, 2);
    const auto expected = fixture.fill_block(0, /*seed=*/23);
    store_block(*offload_cache, /*hash=*/77, /*block_index=*/0);
    const auto untouched = fixture.fill_block(2, /*seed=*/0);

    offload_cache->prefetch({77});
    ASSERT_TRUE(offload_cache->load_into(/*hash=*/77, /*block_index=*/2));
    EXPECT_EQ(fixture.cache_manager->read_block(2), untouched);
    EXPECT_EQ(offload_cache->get_statistics().num_loaded, 0u);

    ASSERT_TRUE(offload_cache->flush_loads());
    EXPECT_EQ(fixture.cache_manager->read_block(2), expected);
    EXPECT_EQ(offload_cache->get_statistics().num_loaded, 1u);

    // Nothing is pending any more, so a second flush writes nothing and counts nothing.
    EXPECT_TRUE(offload_cache->flush_loads());
    EXPECT_EQ(offload_cache->get_statistics().num_loaded, 1u);
}

TEST(TestKVCacheBatchedRestore, ReleasingThePrefetchedBlocksDropsTheLoadsThatWereNotFlushed) {
    BatchedRestoreFixture fixture(4);
    auto offload_cache = make_offload_cache(fixture, 2);
    fixture.fill_block(0, /*seed=*/23);
    store_block(*offload_cache, /*hash=*/77, /*block_index=*/0);
    const auto untouched = fixture.fill_block(3, /*seed=*/5);

    offload_cache->prefetch({77});
    ASSERT_TRUE(offload_cache->load_into(/*hash=*/77, /*block_index=*/3));
    // The round ended without a flush: block 3 may already belong to someone else.
    offload_cache->release_prefetched();

    EXPECT_TRUE(offload_cache->flush_loads());
    EXPECT_EQ(fixture.cache_manager->read_block(3), untouched);
    EXPECT_EQ(offload_cache->get_statistics().num_loaded, 0u);
}

TEST(TestKVCacheBatchedRestore, AWarmUpWritesConsecutiveBlocksOfARoundWithOneFlush) {
    constexpr size_t block_size = 4;
    constexpr size_t num_blocks = 3;
    BatchedRestoreFixture fixture(num_blocks);
    auto offload_cache = make_offload_cache(fixture, num_blocks);
    BlockManager block_manager(num_blocks, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);

    struct CountingSource : IExternalPrefixSource {
        explicit CountingSource(KVCacheOffloadCache& inner) : m_inner(inner) {}
        bool contains(size_t hash) const override {
            return m_inner.contains(hash);
        }
        std::vector<bool> probe(const std::vector<size_t>& chain) override {
            return m_inner.probe(chain);
        }
        void prefetch(const std::vector<size_t>& hashes) override {
            m_inner.prefetch(hashes);
        }
        void release_prefetched() override {
            m_inner.release_prefetched();
        }
        bool load_into(size_t hash, size_t block_index) override {
            ++num_loads;
            return m_inner.load_into(hash, block_index);
        }
        bool flush_loads() override {
            ++num_flushes;
            return m_inner.flush_loads();
        }
        KVCacheOffloadCache& m_inner;
        size_t num_loads = 0;
        size_t num_flushes = 0;
    } source(*offload_cache);

    const auto tokens = make_tokens(num_blocks * block_size + 1);
    auto consumer = make_group(tokens, /*request_id=*/41);
    const auto sequence = consumer->get_running_sequences().at(0);
    std::vector<std::vector<uint8_t>> expected(num_blocks);
    for (size_t block = 0; block < num_blocks; ++block) {
        expected[block] = fixture.fill_block(block, static_cast<uint8_t>(block * 40 + 3));
        store_block(*offload_cache, sequence->get_hash((block + 1) * block_size, block_size), block);
    }
    for (size_t block = 0; block < num_blocks; ++block) {
        fixture.fill_block(block, /*seed=*/0);
    }

    EXPECT_EQ(block_manager.warm_prefix_cache(consumer, source), num_blocks);
    EXPECT_EQ(source.num_loads, num_blocks);
    EXPECT_EQ(source.num_flushes, 1u);
    EXPECT_EQ(offload_cache->get_statistics().num_loaded, num_blocks);

    ASSERT_TRUE(block_manager.restore_cached_blocks(consumer));
    EXPECT_EQ(consumer->get_num_processed_tokens(), num_blocks * block_size);
    const auto& table = block_manager.get_block_table(sequence->get_id(), 0);
    ASSERT_EQ(table.size(), num_blocks);
    for (size_t block = 0; block < num_blocks; ++block) {
        EXPECT_EQ(fixture.cache_manager->read_block(static_cast<size_t>(table[block]->get_index())), expected[block])
            << "logical block " << block;
    }
    block_manager.free_sequence(sequence->get_id());
}

TEST(TestKVCacheBatchedRestore, AFailedFlushUnregistersTheBlocksOfItsRoundAndEndsTheChain) {
    constexpr size_t block_size = 4;
    constexpr size_t num_blocks = 4;
    BlockManager block_manager(num_blocks, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);

    // Two blocks per round; every load is accepted, but the write of the second round fails.
    struct FailingFlushSource : IExternalPrefixSource {
        bool contains(size_t) const override {
            return true;
        }
        std::vector<bool> probe(const std::vector<size_t>& chain) override {
            return std::vector<bool>(chain.size(), true);
        }
        bool load_into(size_t, size_t) override {
            ++num_loads;
            return true;
        }
        bool flush_loads() override {
            return ++num_flushes != 2;
        }
        size_t max_prefetch_blocks() const override {
            return 2;
        }
        size_t num_loads = 0;
        size_t num_flushes = 0;
    } source;

    const auto tokens = make_tokens(num_blocks * block_size + 1);
    auto consumer = make_group(tokens, /*request_id=*/42);
    WarmupStats stats;
    EXPECT_EQ(block_manager.warm_prefix_cache(consumer, source, std::numeric_limits<size_t>::max(), {}, &stats), 2u);
    EXPECT_EQ(source.num_loads, 4u);
    EXPECT_EQ(source.num_flushes, 2u);
    EXPECT_EQ(stats.store_hit_tokens, 2 * block_size);
    EXPECT_EQ(stats.device_hit_tokens, 0u);
    // The blocks of the failed round went back to the allocator, the first round's stay cached but unowned.
    EXPECT_EQ(block_manager.num_free_blocks(), num_blocks);

    // Only the first round is visible under its hashes: the restore stops where the failed round began.
    ASSERT_TRUE(block_manager.restore_cached_blocks(consumer));
    EXPECT_EQ(consumer->get_num_processed_tokens(), 2 * block_size);
    block_manager.free_sequence(consumer->get_running_sequences().at(0)->get_id());
}

TEST(TestKVCacheBatchedRestore, AFailedFlushKeepsTheDeviceHitsOfItsRound) {
    constexpr size_t block_size = 4;
    constexpr size_t num_blocks = 4;
    BlockManager block_manager(num_blocks, /*enable_prefix_caching=*/true, block_size, /*num_layers=*/1);

    // The first two blocks of the chain are still in the device cache; the last two come from the source, in the same
    // round as the device hits.
    const auto tokens = make_tokens(num_blocks * block_size + 1);
    {
        const std::vector<int64_t> first_two(tokens.begin(), tokens.begin() + 2 * block_size);
        auto producer = make_group(first_two, /*request_id=*/50);
        producer->schedule_tokens(first_two.size());
        block_manager.append_slots(producer);
        producer->finish_iteration();
        block_manager.free_sequence(producer->get_running_sequences().at(0)->get_id());
    }

    struct FailingFlushSource : IExternalPrefixSource {
        bool contains(size_t) const override {
            return true;
        }
        std::vector<bool> probe(const std::vector<size_t>& chain) override {
            return std::vector<bool>(chain.size(), true);
        }
        bool load_into(size_t, size_t) override {
            ++num_loads;
            return true;
        }
        bool flush_loads() override {
            return false;
        }
        size_t num_loads = 0;
    } source;

    auto consumer = make_group(tokens, /*request_id=*/52);
    WarmupStats stats;
    EXPECT_EQ(block_manager.warm_prefix_cache(consumer, source, std::numeric_limits<size_t>::max(), {}, &stats), 0u);
    EXPECT_EQ(source.num_loads, 2u);
    EXPECT_EQ(stats.store_hit_tokens, 0u);
    EXPECT_EQ(stats.device_hit_tokens, 2 * block_size);
    EXPECT_EQ(block_manager.num_free_blocks(), num_blocks);

    // The two blocks from the source were dropped with the round; the device hits are still cached under their hashes.
    ASSERT_TRUE(block_manager.restore_cached_blocks(consumer));
    EXPECT_EQ(consumer->get_num_processed_tokens(), 2 * block_size);
    block_manager.free_sequence(consumer->get_running_sequences().at(0)->get_id());
}
