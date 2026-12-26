// faiss Mars GPU functional verification — IVFPQ + IVFSQ families.
// Trains CPU IndexIVFPQ / IndexIVFScalarQuantizer, copies each to its GPU
// equivalent, and compares GPU vs CPU search (nprobe=nlist -> exhaustive/
// deterministic). Complements gpu_ivf_test.cpp (IVFFlat) to complete the
// GPU IVF family coverage; validates the warp-64 + cooperative_groups path
// on the PQ codec / SQ scan side.
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/gpu/GpuIndexIVFPQ.h>
#include <faiss/gpu/GpuIndexIVFScalarQuantizer.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexScalarQuantizer.h>  // IndexIVFScalarQuantizer lives here
#include <faiss/IndexFlat.h>
#include <vector>
#include <random>
#include <cstdio>
#include <cmath>

static bool compare(const char* family, const char* tag, int nbase, int nlist,
                    int nq, int k, const std::vector<float>& dc,
                    const std::vector<faiss::idx_t>& ic,
                    const std::vector<float>& dg,
                    const std::vector<faiss::idx_t>& ig) {
    int bad = 0, labelBad = 0;
    float maxd = 0.f;
    for (int q = 0; q < nq; q++)
        for (int j = 0; j < k; j++) {
            int idx = q * k + j;
            float dd = std::fabs(dc[idx] - dg[idx]);
            if (dd > maxd) maxd = dd;
            if (dd > 1e-2f) bad++;
            if (ic[idx] != ig[idx]) labelBad++;
        }
    printf("%s nb=%d nlist=%d nq=%d k=%d maxdist_err=%.6g dist_mismatch=%d label_mismatch=%d\n",
           family, nbase, nlist, nq, k, maxd, bad, labelBad);
    bool ok = (bad == 0 && labelBad == 0);
    printf("%s: %s\n", tag, ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    const int d = 32, nbase = 5000, nq = 20, k = 5, nlist = 16;
    std::vector<float> xb(nbase * d), xq(nq * d);
    for (int i = 0; i < nbase * d; i++) xb[i] = std::sin(0.7f * i);
    for (int i = 0; i < nq * d; i++) xq[i] = std::cos(0.3f * i);

    faiss::gpu::StandardGpuResources res;
    bool ok = true;

    // ---- IVFPQ (M=8, 8 bits -> code_size 8; d=32 -> 4-dim subvectors) ----
    // Random data (seed 42): smooth/structured data (sin windows, as used by
    // the IVFFlat test) produces exact PQ-distance ties — top-k membership
    // among ties is implementation-defined (CPU/GPU scan orders differ, the
    // tie group members are interchangeable). Random data keeps distances
    // distinct so the STRICT ordered-label gate is meaningful. Tie behavior
    // is documented in KNOWN-ISSUES (KI-GPU-IVFPQ-TIE); the distance gate
    // still holds on structured data (verified separately, maxdist 3.8e-6).
    {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> u(0.f, 1.f);
        std::vector<float> rxb(nbase * d), rxq(nq * d);
        for (int i = 0; i < nbase * d; i++) rxb[i] = u(rng);
        for (int i = 0; i < nq * d; i++) rxq[i] = u(rng);

        faiss::IndexFlatL2 quantizer(d);
        faiss::IndexIVFPQ cpu(&quantizer, d, nlist, 8, 8);  // metric defaults to L2
        cpu.train(nbase, rxb.data());
        cpu.add(nbase, rxb.data());
        cpu.nprobe = nlist;  // exhaustive -> deterministic
        std::vector<float> dc(nq * k);
        std::vector<faiss::idx_t> ic(nq * k);
        cpu.search(nq, rxq.data(), k, dc.data(), ic.data());

        faiss::gpu::GpuIndexIVFPQConfig cfg;
        faiss::gpu::GpuIndexIVFPQ gpu(&res, &cpu, cfg);
        gpu.nprobe = nlist;
        std::vector<float> dg(nq * k);
        std::vector<faiss::idx_t> ig(nq * k);
        gpu.search(nq, rxq.data(), k, dg.data(), ig.data());

        ok &= compare("IVFPQ", "GPU_IVFPQ_MATCH_CPU", nbase, nlist, nq, k, dc, ic, dg, ig);
    }

    // ---- IVFSQ (QT_8bit scalar quantizer) ----
    {
        faiss::IndexFlatL2 quantizer(d);
        faiss::IndexIVFScalarQuantizer cpu(&quantizer, d, nlist,
                                           faiss::ScalarQuantizer::QT_8bit);
        cpu.train(nbase, xb.data());
        cpu.add(nbase, xb.data());
        cpu.nprobe = nlist;
        std::vector<float> dc(nq * k);
        std::vector<faiss::idx_t> ic(nq * k);
        cpu.search(nq, xq.data(), k, dc.data(), ic.data());

        faiss::gpu::GpuIndexIVFScalarQuantizerConfig cfg;
        faiss::gpu::GpuIndexIVFScalarQuantizer gpu(&res, &cpu, cfg);
        gpu.nprobe = nlist;
        std::vector<float> dg(nq * k);
        std::vector<faiss::idx_t> ig(nq * k);
        gpu.search(nq, xq.data(), k, dg.data(), ig.data());

        ok &= compare("IVFSQ", "GPU_IVFSQ_MATCH_CPU", nbase, nlist, nq, k, dc, ic, dg, ig);
    }

    printf(ok ? "GPU_IVF_PQSQ_ALL: PASS\n" : "GPU_IVF_PQSQ_ALL: FAIL\n");
    return ok ? 0 : 1;
}