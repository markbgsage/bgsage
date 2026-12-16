// Standalone experimental finalist evaluation. Uses S13's runtime-selected INT8 path.
#include "bgbot/direct_cubeful.h"
#include <memory>
#include <string>

using namespace bgbot;
using namespace bgbot::dcfn_v6;

namespace {
struct Compact {
    SharedStemFp16 stem;
    PackedLinearInt8 proj, up, down, gate;
    float out[48], bias;
    bool vnni = has_avx_vnni_runtime();
    bool forecast_only = false;

    explicit Compact(const char* path) {
        std::ifstream f(path, std::ios::binary);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        auto read = [&](auto* dst, int n) {
            f.read(reinterpret_cast<char*>(dst), n*sizeof(*dst));
        };
        char magic[8];
        read(magic,8);
        forecast_only = std::string(magic,8)=="JEPAF001";
        if (!forecast_only && std::string(magic,8)!="JEPAC001") throw std::runtime_error("wrong format");
        stem.S=128;
        stem.S2=256;
        stem.glob_dim=87;
        stem.E_808.allocate(808*256);
        stem.W_glob.allocate(87*256);
        stem.b_stem.allocate(256);
        read(stem.E_808.ptr,808*256);
        read(stem.W_glob.ptr,87*256);
        read(stem.b_stem.ptr,256);
        auto layer = [&](PackedLinearInt8& dst, int k, int m) {
            std::vector<int8_t> q(k*m);
            std::vector<float> scale(m), bias(m);
            read(q.data(),k*m);
            read(scale.data(),m);
            read(bias.data(),m);
            dst.pack_from_i8_km(k,m,q.data(),scale.data(),bias.data());
        };
        layer(proj,128,64);
        layer(up,64,192);
        layer(down,96,64);
        layer(gate,224,96);
        read(out,48);
        read(&bias,1);
    }

    template<bool UseVnni>
    float eval(const Board& post, const float* globals, const float* ctx) const {
        alignas(64) float joined[224]{}, tmp[192], act[96];
        alignas(64) uint8_t work[256];
        stem.compute_h0_direct(post,globals,joined+64);
        std::copy_n(ctx,23,joined+192);
        using V6 = UnifiedDcfnV6;
        V6::matvec_int8_1row<false,UseVnni>(proj,joined+64,work,joined);
        V6::matvec_int8_1row<false,UseVnni>(up,joined,work,tmp);
        dcfn_v5::UnifiedDcfnV5::apply_reglu_pair(tmp,96,act);
        V6::matvec_int8_1row<true,UseVnni>(down,act,work,joined);
        // Keep the gate's dynamic activation scale independent of all hidden
        // coordinates other than the predicted response and the cube state.
        if (forecast_only) std::fill(joined+27,joined+192,0.f);
        V6::matvec_int8_1row<false,UseVnni>(gate,joined,work,tmp);
        dcfn_v5::UnifiedDcfnV5::apply_reglu_pair(tmp,48,act);
        float value=bias;
        for (int i=0; i<48; ++i) value+=out[i]*act[i];
        return value;
    }
};
}

extern "C" __declspec(dllexport) void* load_compact(const char* path) {
    try { return new Compact(path); } catch (...) { return nullptr; }
}

extern "C" __declspec(dllexport) void free_compact(Compact* net) { delete net; }

// Input rows contain the mover's 26 post-play points. Context owner is relative
// to the original mover. This adapter only supports unlimited Jacoby + beavers.
extern "C" __declspec(dllexport) void evaluate_compact(
        const Compact* net, int n, const int8_t* boards, const int32_t* context,
        int32_t* ids, float* values) {
    for (int i=0; i<n; ++i) {
        Board post{};
        std::copy_n(boards+26*i,26,post.begin());
        alignas(64) float g[MAX_GLOB_DIM]{}, ctx[23];
        bool race=false;
        ids[i]=classify_and_encode_v6(flip(post),post,race,g,nullptr,35,2);
        values[i]=0;
        if (ids[i]>=29) continue;
        CubeInfo ci{};
        ci.cube_value=context[2*i];
        const int owner=context[2*i+1];
        ci.owner=owner==0 ? CubeOwner::CENTERED : owner==1 ? CubeOwner::OPPONENT : CubeOwner::PLAYER;
        ci.jacoby=true;
        ci.beaver=true;
        dcfn_v4::encode_ctx23(ci,true,dcfn_detail::universal_payoff_psi20,ctx);
        values[i]=net->vnni ? net->eval<true>(post,g,ctx) : net->eval<false>(post,g,ctx);
    }
}
