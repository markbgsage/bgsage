// Training-only capture of the exact inputs to the packed v6 board head.
#include "bgbot/direct_cubeful.h"
#include <memory>

using namespace bgbot;
using namespace bgbot::dcfn_v6;
static std::unique_ptr<UnifiedDcfnV6> net;

extern "C" __declspec(dllexport) int init_net(const char* path) {
    try {
        std::ifstream in(path, std::ios::binary);
        DcfnV6Header h{};
        if (!in.read(reinterpret_cast<char*>(&h), sizeof(h))) return 1;
        net = std::make_unique<UnifiedDcfnV6>();
        net->load_from_stream(in, h);
        for (const auto& sp : net->specs)
            if (sp.F > 256 || sp.head_out != 96) return 2;
        return 0;
    } catch (...) { return 3; }
}

// Rows in roller perspective, including bar counts.
extern "C" __declspec(dllexport) void capture(int n, const int8_t* rows, int cube,
        uint8_t* ids, uint8_t* tokens, float* meta, float* check) {
    for (int i = 0; i < n; ++i) {
        Board b{};
        std::copy_n(rows + 26*i, 26, b.begin());
        BoardSummaryV6 s{};
        net->encode_single_board_summary(b, flip(b), s, -1, cube != 0);
        auto& sc = UnifiedDcfnV6::tls_scratch_v6();
        ids[i] = static_cast<uint8_t>(s.spec_id);
        auto* dest = tokens + 256*i;
        const int dim = net->specs[s.spec_id].F;
        std::fill(dest + dim, dest + 256, 128);
        meta[17*i] = quantize_row_u8_scalar(sc.feat_buf, dim, dest);
        std::copy_n(s.phase16, 16, meta + 17*i + 1);
        if (check) std::copy_n(s.head_buf, 96, check + 96*i);
    }
}
