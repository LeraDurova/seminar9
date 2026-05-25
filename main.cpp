#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <execution>
#include <iostream>
#include <iterator>
#include <mutex>
#include <numeric>
#include <queue>
#include <random>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------
// Telemetry sample and thread-safe queue
// ---------------------------------------------------------------------------

struct TelemetryReading {
    int sensor_id = 0;
    double value = 0.0;
};

template <typename T>
class ThreadSafeQueue {
public:
    void push(T item) {
        {
            std::lock_guard lock(mutex_);
            if (closed_) {
                return;
            }
            queue_.push(std::move(item));
        }
        cv_.notify_one();
    }

    bool pop(T& item) {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [this] { return closed_ || !queue_.empty(); });
        if (queue_.empty()) {
            return false;
        }
        item = std::move(queue_.front());
        queue_.pop();
        return true;
    }

    void close() {
        {
            std::lock_guard lock(mutex_);
            closed_ = true;
        }
        cv_.notify_all();
    }

private:
    std::queue<T> queue_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool closed_ = false;
};

// ---------------------------------------------------------------------------
// Aggregated metrics (thread-safe merge)
// ---------------------------------------------------------------------------

struct ProcessingResult {
    long long squared_norm = 0;
    double normalized_sum = 0.0;
    std::size_t filtered_count = 0;
    std::size_t large_value_count = 0;
    double last_prefix_log = 0.0;
    long long abs_diff_sum = 0;
};

class ResultAggregator {
public:
    void merge(const ProcessingResult& local) {
        std::lock_guard lock(mutex_);
        total_.squared_norm += local.squared_norm;
        total_.normalized_sum += local.normalized_sum;
        total_.filtered_count += local.filtered_count;
        total_.large_value_count += local.large_value_count;
        total_.last_prefix_log = local.last_prefix_log;
        total_.abs_diff_sum += local.abs_diff_sum;
        batches_processed_.fetch_add(1, std::memory_order_relaxed);
    }

    ProcessingResult snapshot() const {
        std::lock_guard lock(mutex_);
        return total_;
    }

    std::size_t batches() const {
        return batches_processed_.load();
    }

private:
    mutable std::mutex mutex_;
    ProcessingResult total_{};
    std::atomic<std::size_t> batches_processed_{0};
};

// ---------------------------------------------------------------------------
// Parallel batch processing
// ---------------------------------------------------------------------------

ProcessingResult process_batch(std::vector<TelemetryReading> batch) {
    ProcessingResult result;

    if (batch.empty()) {
        return result;
    }

    std::vector<double> values;
    values.reserve(batch.size());
    for (const auto& r : batch) {
        values.push_back(r.value);
    }

    // Reference stream B = A - small offset (task 5 style comparison)
    std::vector<double> reference(values.size());
    std::transform(
        std::execution::par,
        values.begin(),
        values.end(),
        reference.begin(),
        [](double v) { return v - 0.5; });

    auto mismatch_pair = std::mismatch(
        std::execution::par,
        values.begin(),
        values.end(),
        reference.begin());
    if (mismatch_pair.first != values.end()) {
        (void)std::distance(values.begin(), mismatch_pair.first);
    }

    result.abs_diff_sum = std::transform_reduce(
        std::execution::par_unseq,
        values.begin(),
        values.end(),
        reference.begin(),
        0LL,
        std::plus<>(),
        [](double a, double b) {
            return static_cast<long long>(std::llround(std::abs(a - b)));
        });

    // Filter positives (task 1: copy_if par_unseq)
    std::vector<double> positives;
    positives.reserve(values.size());
    std::copy_if(
        std::execution::par_unseq,
        values.begin(),
        values.end(),
        std::back_inserter(positives),
        [](double x) { return x > 0.0; });

    result.filtered_count = positives.size();

    if (!positives.empty()) {
        result.squared_norm = std::transform_reduce(
            std::execution::par,
            positives.begin(),
            positives.end(),
            0LL,
            std::plus<>(),
            [](double x) {
                const auto v = static_cast<long long>(x);
                return v * v;
            });

        const double total = std::reduce(std::execution::par, positives.begin(), positives.end(), 0.0);
        if (total > 0.0) {
            std::transform(
                std::execution::par_unseq,
                positives.begin(),
                positives.end(),
                positives.begin(),
                [total](double x) { return x / total; });
            result.normalized_sum = std::reduce(std::execution::par, positives.begin(), positives.end(), 0.0);
        }
    }

    // Filter even integers, sort, count large (task 3)
    std::vector<int> even_ints;
    even_ints.reserve(values.size());
    std::copy_if(
        std::execution::par_unseq,
        values.begin(),
        values.end(),
        std::back_inserter(even_ints),
        [](double x) {
            const auto iv = static_cast<int>(x);
            return iv % 2 == 0;
        });

    std::sort(std::execution::par, even_ints.begin(), even_ints.end());
    result.large_value_count = static_cast<std::size_t>(std::count_if(
        std::execution::par,
        even_ints.begin(),
        even_ints.end(),
        [](int x) { return x > 1'000'000; }));

    // Prefix sum + log transform (task 4)
    std::vector<int> int_values(values.size());
    std::transform(
        std::execution::par_unseq,
        values.begin(),
        values.end(),
        int_values.begin(),
        [](double v) { return static_cast<int>(std::llround(v)); });

    std::vector<long long> prefix(int_values.size());
    std::inclusive_scan(
        std::execution::par,
        int_values.begin(),
        int_values.end(),
        prefix.begin(),
        std::plus<>{});

    std::vector<double> logs(prefix.size());
    std::transform(
        std::execution::par_unseq,
        prefix.begin(),
        prefix.end(),
        logs.begin(),
        [](long long x) { return std::log1p(static_cast<double>(x)); });

    if (!logs.empty()) {
        result.last_prefix_log = logs.back();
    }

    return result;
}

// ---------------------------------------------------------------------------
// Runtime configuration
// ---------------------------------------------------------------------------

struct Config {
    int sensor_count = 100;
    int sensor_threads = 4;
    int processor_threads = 4;
    int samples_per_sensor = 2000;
    std::size_t batch_size = 50'000;
};

// ---------------------------------------------------------------------------
// Sensor input threads
// ---------------------------------------------------------------------------

void sensor_worker(
    int thread_id,
    int sensors_begin,
    int sensors_end,
    int samples_per_sensor,
    ThreadSafeQueue<TelemetryReading>& out_queue,
    std::atomic<bool>& stop_flag) {
    std::mt19937 rng(static_cast<unsigned>(thread_id + 1));
    std::uniform_real_distribution<double> value_dist(-1000.0, 1000.0);

    for (int sensor = sensors_begin; sensor < sensors_end && !stop_flag.load(); ++sensor) {
        for (int s = 0; s < samples_per_sensor && !stop_flag.load(); ++s) {
            TelemetryReading reading;
            reading.sensor_id = sensor;
            reading.value = value_dist(rng);
            out_queue.push(reading);
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatcher: batches readings for the processing pool
// ---------------------------------------------------------------------------

void dispatcher_worker(
    ThreadSafeQueue<TelemetryReading>& input_queue,
    ThreadSafeQueue<std::vector<TelemetryReading>>& batch_queue,
    std::size_t batch_size,
    std::atomic<bool>& stop_flag) {
    std::vector<TelemetryReading> batch;
    batch.reserve(batch_size);

    while (!stop_flag.load()) {
        TelemetryReading item;
        if (!input_queue.pop(item)) {
            break;
        }
        batch.push_back(item);
        if (batch.size() >= batch_size) {
            batch_queue.push(std::move(batch));
            batch.clear();
            batch.reserve(batch_size);
        }
    }

    if (!batch.empty()) {
        batch_queue.push(std::move(batch));
    }
    batch_queue.close();
}

// ---------------------------------------------------------------------------
// Processing pool
// ---------------------------------------------------------------------------

void processor_worker(
    ThreadSafeQueue<std::vector<TelemetryReading>>& batch_queue,
    ResultAggregator& aggregator,
    std::atomic<std::size_t>& processed_samples) {
    std::vector<TelemetryReading> batch;
    while (batch_queue.pop(batch)) {
        processed_samples += batch.size();
        aggregator.merge(process_batch(std::move(batch)));
    }
}

// ---------------------------------------------------------------------------
// Storage / visualizer
// ---------------------------------------------------------------------------

void visualizer_worker(
    const ResultAggregator& aggregator,
    std::atomic<std::size_t>& processed_samples,
    std::atomic<bool>& stop_flag) {
    using namespace std::chrono_literals;
    while (!stop_flag.load()) {
        std::this_thread::sleep_for(500ms);
        const auto stats = aggregator.snapshot();
        std::cout << "[stats] batches=" << aggregator.batches()
                  << " samples=" << processed_samples.load()
                  << " filtered=" << stats.filtered_count
                  << " L2_sq=" << stats.squared_norm
                  << " norm_sum=" << stats.normalized_sum
                  << " large_even=" << stats.large_value_count
                  << " last_log=" << stats.last_prefix_log
                  << " abs_diff_sum=" << stats.abs_diff_sum
                  << '\n';
    }
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main() {
    try {
        const Config cfg;
        std::cout << "Hardware threads: " << std::thread::hardware_concurrency() << '\n';
        std::cout << "Sensors: " << cfg.sensor_count
                  << ", samples/sensor: " << cfg.samples_per_sensor << '\n';

        ThreadSafeQueue<TelemetryReading> input_queue;
        ThreadSafeQueue<std::vector<TelemetryReading>> batch_queue;
        ResultAggregator aggregator;
        std::atomic<bool> stop_flag{false};
        std::atomic<std::size_t> processed_samples{0};

        const int sensors_per_thread =
            (cfg.sensor_count + cfg.sensor_threads - 1) / cfg.sensor_threads;

        std::vector<std::thread> sensor_threads;
        sensor_threads.reserve(static_cast<std::size_t>(cfg.sensor_threads));
        for (int t = 0; t < cfg.sensor_threads; ++t) {
            const int begin = t * sensors_per_thread;
            const int end = std::min(begin + sensors_per_thread, cfg.sensor_count);
            if (begin >= end) {
                break;
            }
            sensor_threads.emplace_back(
                sensor_worker,
                t,
                begin,
                end,
                cfg.samples_per_sensor,
                std::ref(input_queue),
                std::ref(stop_flag));
        }

        std::thread dispatcher(
            dispatcher_worker,
            std::ref(input_queue),
            std::ref(batch_queue),
            cfg.batch_size,
            std::ref(stop_flag));

        std::vector<std::thread> processors;
        processors.reserve(static_cast<std::size_t>(cfg.processor_threads));
        for (int i = 0; i < cfg.processor_threads; ++i) {
            processors.emplace_back(
                processor_worker,
                std::ref(batch_queue),
                std::ref(aggregator),
                std::ref(processed_samples));
        }

        std::thread visualizer(
            visualizer_worker,
            std::cref(aggregator),
            std::ref(processed_samples),
            std::ref(stop_flag));

        for (auto& th : sensor_threads) {
            th.join();
        }

        stop_flag.store(true);
        input_queue.close();

        dispatcher.join();
        for (auto& th : processors) {
            th.join();
        }

        stop_flag.store(true);
        visualizer.join();

        const auto final_stats = aggregator.snapshot();
        std::cout << "\n=== Final report ===\n";
        std::cout << "Batches processed: " << aggregator.batches() << '\n';
        std::cout << "Total samples: " << processed_samples.load() << '\n';
        std::cout << "Filtered positives: " << final_stats.filtered_count << '\n';
        std::cout << "Squared L2 norm: " << final_stats.squared_norm << '\n';
        std::cout << "Normalized sum: " << final_stats.normalized_sum << '\n';
        std::cout << "Large even count: " << final_stats.large_value_count << '\n';
        std::cout << "Last prefix log: " << final_stats.last_prefix_log << '\n';
        std::cout << "Sum of abs differences: " << final_stats.abs_diff_sum << '\n';
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
