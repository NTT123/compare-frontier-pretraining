// Per-file negative log-likelihood of GGUF (4-bit) models with llama.cpp.
// Input: a file with one sequence per line, its token ids separated by spaces; the first id is the unscored start
// token. Output (stdout): one line per sequence, the total negative log-likelihood in nats of tokens 1..n-1.
// Tokenization is done by the caller (anchors/engines/llamacpp.py) with the model's Hugging Face tokenizer, so the
// token ids are the same as for the other engines. Short sequences are packed into one batch as separate sequences;
// a sequence longer than the batch is fed in chunks. The context is cleared after every batch.
//
// Build: scripts/build_llamacpp.sh
// Usage: llama_score <model.gguf> <token-id file> [n_batch=2048] [n_ctx=4096]
#include "llama.h"

#include <cmath>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static double token_nll(const float * logits, int n_vocab, llama_token target) {
    float mx = logits[0];
    for (int v = 1; v < n_vocab; v++) mx = logits[v] > mx ? logits[v] : mx;
    double s = 0.0;
    for (int v = 0; v < n_vocab; v++) s += std::exp((double) logits[v] - mx);
    return std::log(s) + mx - logits[target];
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.gguf tokens.txt [n_batch] [n_ctx]\n", argv[0]); return 1; }
    const int n_batch = argc > 3 ? atoi(argv[3]) : 2048;
    const int n_ctx = argc > 4 ? atoi(argv[4]) : 4096;

    std::vector<std::vector<llama_token>> docs;
    std::ifstream in(argv[2]);
    for (std::string line; std::getline(in, line);) {
        std::istringstream ss(line); std::vector<llama_token> t; long v;
        while (ss >> v) t.push_back((llama_token) v);
        docs.push_back(t);
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = -1;  // everything on the GPU
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    // Recurrent and hybrid models (Qwen3.5, Nemotron-H, Kimi-Linear, ...) give wrong log-likelihoods when several documents
    // are packed into one batch (Qwen3.5-9B: 13382 vs 399 nats on a 4096-byte document), so they get one document per
    // batch; LLAMA_SCORE_SINGLE=1 forces that for any model.
    const bool single = llama_model_is_recurrent(model) || llama_model_is_hybrid(model) || getenv("LLAMA_SCORE_SINGLE");
    const int n_seq_max = single ? 1 : 64;
    fprintf(stderr, "n_seq_max %d\n", n_seq_max);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_batch; cp.n_ubatch = n_batch; cp.n_seq_max = n_seq_max; cp.kv_unified = true;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "cannot create context\n"); return 1; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int n_train = llama_model_n_ctx_train(model);
    llama_memory_t mem = llama_get_memory(ctx);
    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<double> nll(docs.size(), 0.0);

    auto decode = [&](void) {
        if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "llama_decode failed\n"); exit(1); }
    };
    auto add = [&](llama_token tok, llama_pos pos, llama_seq_id seq) {
        int i = batch.n_tokens++;
        batch.token[i] = tok; batch.pos[i] = pos; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = seq; batch.logits[i] = 1;
    };

    size_t d = 0;
    while (d < docs.size()) {
        const auto & first = docs[d];
        if ((int) first.size() > n_train || (int) first.size() > n_ctx) {
            fprintf(stderr, "document %zu has %zu tokens, more than the context\n", d, first.size()); return 1;
        }
        llama_memory_clear(mem, true);
        if ((int) first.size() > n_batch) {
            // long document: chunks into sequence 0; logits of position p predict token p+1
            const auto & t = first;
            for (size_t s = 0; s < t.size(); s += n_batch) {
                batch.n_tokens = 0;
                size_t e = std::min(t.size(), s + (size_t) n_batch);
                for (size_t p = s; p < e; p++) add(t[p], (llama_pos) p, 0);
                decode();
                double acc = 0.0;
                #pragma omp parallel for reduction(+ : acc) schedule(static)
                for (long p = (long) s; p < (long) e; p++)
                    if ((size_t) p + 1 < t.size()) acc += token_nll(llama_get_logits_ith(ctx, (int32_t) (p - s)), n_vocab, t[p + 1]);
                nll[d] += acc;
            }
            d++;
            continue;
        }
        // pack whole documents as separate sequences until the batch is full
        batch.n_tokens = 0;
        std::vector<std::pair<size_t, int>> packed;  // (doc index, first batch row)
        while (d < docs.size() && (int) packed.size() < n_seq_max && batch.n_tokens + (int) docs[d].size() <= n_batch) {
            packed.push_back({d, batch.n_tokens});
            for (size_t p = 0; p < docs[d].size(); p++) add(docs[d][p], (llama_pos) p, (llama_seq_id) (packed.size() - 1));
            d++;
        }
        decode();
        // log-softmax of every scored position on the CPU, in parallel over (document, position) pairs
        std::vector<std::pair<int, int>> jobs;  // (packed index, position)
        for (int j = 0; j < (int) packed.size(); j++)
            for (int p = 0; p + 1 < (int) docs[packed[j].first].size(); p++) jobs.push_back({j, p});
        std::vector<double> part(jobs.size());
        #pragma omp parallel for schedule(static)
        for (long q = 0; q < (long) jobs.size(); q++) {
            auto [j, p] = jobs[q];
            const auto & [k, row] = packed[j];
            part[q] = token_nll(llama_get_logits_ith(ctx, row + p), n_vocab, docs[k][p + 1]);
        }
        for (size_t q = 0; q < jobs.size(); q++) nll[packed[jobs[q].first].first] += part[q];
        if (d % 200 < packed.size()) fprintf(stderr, "%zu/%zu documents\n", d, docs.size());
    }
    for (double v : nll) printf("%.6f\n", v);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
