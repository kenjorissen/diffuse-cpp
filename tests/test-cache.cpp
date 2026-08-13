#include "diffuse-cache.h"
#include "diffuse-graph.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#define ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); \
        return 1; \
    } \
} while (0)

static double nmse(const float * reference, const float * actual, size_t count) {
    double squared_error = 0.0;
    double squared_reference = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double diff = (double)actual[i] - reference[i];
        squared_error += diff * diff;
        squared_reference += (double)reference[i] * reference[i];
    }
    return squared_error / std::max(squared_reference, 1e-30);
}

static double cache_nmse(const diffuse_step_cache & reference,
                         const diffuse_step_cache & actual) {
    double squared_error = 0.0;
    double squared_reference = 0.0;
    for (int il = 0; il < reference.n_layer; ++il) {
        for (size_t i = 0; i < reference.K[il].size(); ++i) {
            const double k_diff = (double)actual.K[il][i] - reference.K[il][i];
            const double v_diff = (double)actual.V[il][i] - reference.V[il][i];
            squared_error += k_diff * k_diff + v_diff * v_diff;
            squared_reference += (double)reference.K[il][i] * reference.K[il][i]
                               + (double)reference.V[il][i] * reference.V[il][i];
        }
    }
    return squared_error / std::max(squared_reference, 1e-30);
}

static void print_cache_diagnostics(const diffuse_step_cache & reference,
                                    const diffuse_step_cache & actual) {
    const size_t count = reference.K[0].size();
    fprintf(stderr, "layer 0: K NMSE=%.6g, V NMSE=%.6g\n",
            nmse(reference.K[0].data(), actual.K[0].data(), count),
            nmse(reference.V[0].data(), actual.V[0].data(), count));
    for (size_t i = 0; i < std::min<size_t>(4, count); ++i) {
        fprintf(stderr, "  K[%zu] CPU=%g device=%g; V[%zu] CPU=%g device=%g\n",
                i, reference.K[0][i], actual.K[0][i],
                i, reference.V[0][i], actual.V[0][i]);
    }
}

static int top_token(const float * logits, int n_vocab) {
    return (int)std::distance(logits, std::max_element(logits, logits + n_vocab));
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "SKIP: cache comparison requires MODEL DEVICE\n");
        return 0;
    }

    const char * model_path = argv[1];
    const char * device_name = argv[2];
    const double max_active_logits_nmse = argc > 3 ? std::atof(argv[3]) : 2e-3;
    constexpr int n_total = 8;
    constexpr int n_prompt = 4;
    constexpr int n_threads = 4;

    using model_ptr = std::unique_ptr<diffuse_model, decltype(&diffuse_model_free)>;
    using context_ptr = std::unique_ptr<diffuse_context, decltype(&diffuse_context_free)>;
    model_ptr cpu_model(diffuse_model_load(model_path, n_threads), diffuse_model_free);
    model_ptr device_model(
        diffuse_model_load(model_path, n_threads, device_name), diffuse_model_free);
    ASSERT(cpu_model != nullptr, "CPU model should load");
    ASSERT(device_model != nullptr, "device model should load");

    const auto & hp = diffuse_model_hparams(cpu_model.get());
    context_ptr cpu_ctx(
        diffuse_context_new(cpu_model.get(), n_total, n_threads), diffuse_context_free);
    context_ptr device_ctx(
        diffuse_context_new(device_model.get(), n_total, n_threads), diffuse_context_free);
    ASSERT(cpu_ctx != nullptr, "CPU context should initialize");
    ASSERT(device_ctx != nullptr, "device context should initialize");

    diffuse_step_cache cpu_cache;
    diffuse_step_cache device_cache;
    cpu_cache.init(n_total, n_prompt, (int)hp.n_layer,
                   (int)hp.n_embd_head(), (int)hp.n_head);
    device_cache.init(n_total, n_prompt, (int)hp.n_layer,
                      (int)hp.n_embd_head(), (int)hp.n_head);

    std::vector<int32_t> tokens(n_total, 1);
    std::vector<float> cpu_logits((size_t)n_total * hp.n_vocab);
    std::vector<float> device_logits(cpu_logits.size());

    ASSERT(diffuse_forward_full(cpu_ctx.get(), tokens.data(), n_total,
                                cpu_logits.data(), &cpu_cache),
           "CPU full cached forward should succeed");
    ASSERT(diffuse_forward_full(device_ctx.get(), tokens.data(), n_total,
                                device_logits.data(), &device_cache),
           "device full cached forward should succeed");

    const double full_logits_nmse = nmse(cpu_logits.data(), device_logits.data(),
                                         cpu_logits.size());
    const double full_cache_nmse = cache_nmse(cpu_cache, device_cache);
    fprintf(stderr, "%s full cached forward: logits NMSE=%.6g, K/V NMSE=%.6g\n",
            device_name, full_logits_nmse, full_cache_nmse);
    if (full_cache_nmse > 2e-3) {
        print_cache_diagnostics(cpu_cache, device_cache);
    }
    ASSERT(full_logits_nmse <= 2e-3, "full cached logits should match CPU");
    ASSERT(full_cache_nmse <= 2e-3, "full cached K/V should match CPU");

    // Isolate active-set graph accuracy from error accumulated while creating
    // the initial device cache. Real generation retains the device values;
    // the full-cache assertion above bounds that separate transfer.
    device_cache.K = cpu_cache.K;
    device_cache.V = cpu_cache.V;
    cpu_cache.update_seq(tokens.data(), n_total);
    device_cache.update_seq(tokens.data(), n_total);

    const std::vector<int> cached_positions = {0, 1, 2, 3};
    const std::vector<int> active_positions = {4, 5, 6, 7};
    const std::vector<int32_t> active_tokens = {2, 3, 4, 5};
    const std::vector<int32_t> active_pos_indices = {4, 5, 6, 7};
    cpu_logits.resize((size_t)active_tokens.size() * hp.n_vocab);
    device_logits.resize(cpu_logits.size());

    ASSERT(diffuse_forward_cached(cpu_ctx.get(),
                                  active_tokens.data(), active_pos_indices.data(),
                                  (int)active_tokens.size(), n_total, &cpu_cache,
                                  cached_positions, active_positions,
                                  cpu_logits.data()),
           "CPU active-set cached forward should succeed");
    ASSERT(diffuse_forward_cached(device_ctx.get(),
                                  active_tokens.data(), active_pos_indices.data(),
                                  (int)active_tokens.size(), n_total, &device_cache,
                                  cached_positions, active_positions,
                                  device_logits.data()),
           "device active-set cached forward should succeed");

    const double active_logits_nmse = nmse(cpu_logits.data(), device_logits.data(),
                                           cpu_logits.size());
    const double active_cache_nmse = cache_nmse(cpu_cache, device_cache);
    fprintf(stderr, "%s active-set cached forward: logits NMSE=%.6g, K/V NMSE=%.6g\n",
            device_name, active_logits_nmse, active_cache_nmse);
    for (size_t i = 0; i < active_tokens.size(); ++i) {
        fprintf(stderr, "  active[%zu] top token: CPU=%d device=%d\n", i,
                top_token(cpu_logits.data() + i * hp.n_vocab, (int)hp.n_vocab),
                top_token(device_logits.data() + i * hp.n_vocab, (int)hp.n_vocab));
    }
    ASSERT(active_logits_nmse <= max_active_logits_nmse,
           "active-set cached logits should match CPU");
    ASSERT(active_cache_nmse <= 2e-3, "active-set cached K/V should match CPU");

    diffuse_sampler_params params;
    params.n_steps = 3;
    params.use_cache = true;
    params.cache_keep_active = 1;
    int callbacks = 0;
    const std::vector<int32_t> prompt = {1, 2};
    const auto generated = diffuse_generate(
        device_ctx.get(), prompt, 6, params,
        [&callbacks](int, int, const std::vector<int32_t> &) { ++callbacks; });
    ASSERT(generated.size() == 6, "cached generation should return every requested token");
    ASSERT(callbacks == params.n_steps, "cached generation should complete every fixed step");
    ASSERT(std::find(generated.begin(), generated.end(), (int32_t)hp.mask_token_id)
               == generated.end(),
           "cached generation should leave no mask tokens");

    fprintf(stderr, "PASS: %s inter-step cache matches CPU\n", device_name);
    return 0;
}
