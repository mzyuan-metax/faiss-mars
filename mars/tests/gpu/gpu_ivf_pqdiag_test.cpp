// faiss Mars GPU IVFPQ tie diagnostic: ordered vs SET label comparison.
// Hypothesis: PQ-compressed distances create exact ties; CPU and GPU scan
// lists in different orders -> different tie-break order -> ordered labels
// differ while distances and neighbor SETS agree. This test separates the
// two: gate = distance match + neighbor-set match (ordered is informational).
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/gpu/GpuIndexIVFPQ.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/IndexFlat.h>
#include <vector>
#include <set>
#include <cstdio>
#include <cmath>

int main() {
    const int d = 32, nbase = 5000, nq = 20, k = 5, nlist = 16;
    std::vector<float> xb(nbase * d), xq(nq * d);
    for (int i = 0; i < nbase * d; i++) xb[i] = std::sin(0.7f * i);
    for (int i = 0; i < nq * d; i++) xq[i] = std::cos(0.3f * i);

    faiss::IndexFlatL2 quantizer(d);
    faiss::IndexIVFPQ cpu(&quantizer, d, nlist, 8, 8);
    cpu.train(nbase, xb.data());
    cpu.add(nbase, xb.data());
    cpu.nprobe = nlist;
    std::vector<float> dc(nq * k);
    std::vector<faiss::idx_t> ic(nq * k);
    cpu.search(nq, xq.data(), k, dc.data(), ic.data());

    faiss::gpu::StandardGpuResources res;
    faiss::gpu::GpuIndexIVFPQConfig cfg;
    faiss::gpu::GpuIndexIVFPQ gpu(&res, &cpu, cfg);
    gpu.nprobe = nlist;
    std::vector<float> dg(nq * k);
    std::vector<faiss::idx_t> ig(nq * k);
    gpu.search(nq, xq.data(), k, dg.data(), ig.data());

    int orderedBad = 0, setBadQ = 0, tiedRankBad = 0, distBad = 0;
    float maxd = 0.f;
    int firstSetBadQ = -1;
    for (int q = 0; q < nq; q++) {
        std::set<faiss::idx_t> sc(ic.begin() + q * k, ic.begin() + q * k + k);
        std::set<faiss::idx_t> sg(ig.begin() + q * k, ig.begin() + q * k + k);
        if (sc != sg) { setBadQ++; if (firstSetBadQ < 0) firstSetBadQ = q; }
        for (int j = 0; j < k; j++) {
            int idx = q * k + j;
            float dd = std::fabs(dc[idx] - dg[idx]);
            if (dd > maxd) maxd = dd;
            if (dd > 1e-2f) distBad++;
            if (ic[idx] != ig[idx]) {
                orderedBad++;
                if (dd <= 1e-4f) tiedRankBad++;  // same-rank distance equal -> tie
            }
        }
    }
    printf("IVFPQ_TIE_DIAG maxdist_err=%.6g dist_mismatch=%d ordered_label_mismatch=%d "
           "tied_rank_mismatch=%d set_mismatch_queries=%d/%d\n",
           maxd, distBad, orderedBad, tiedRankBad, setBadQ, nq);
    if (firstSetBadQ >= 0) {
        int q = firstSetBadQ;
        printf("query %d CPU ids:", q);
        for (int j = 0; j < k; j++) printf(" %d", (int)ic[q * k + j]);
        printf(" dists:");
        for (int j = 0; j < k; j++) printf(" %.6g", dc[q * k + j]);
        printf("\nquery %d GPU ids:", q);
        for (int j = 0; j < k; j++) printf(" %d", (int)ig[q * k + j]);
        printf(" dists:");
        for (int j = 0; j < k; j++) printf(" %.6g", dg[q * k + j]);
        printf("\n");
    }
    bool ok = (distBad == 0 && setBadQ == 0);
    printf("IVFPQ_SET_MATCH_CPU: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}