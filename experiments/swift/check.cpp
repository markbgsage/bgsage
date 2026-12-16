// SPDX-License-Identifier: MPL-2.0
// Test the packed kernels independently from search and from benchmark choices.
#include "bgbot/direct_cubeful.h"
using namespace bgbot;
extern "C" __declspec(dllexport) void probe(int n, const int8_t* boards,
                                             const int32_t* ctx, float* dest) {
    auto* net = swift::model();
    for (int i=0;i<n;++i) {
        Board b{};
        std::copy_n(boards+i*26,26,b.begin());
        CubeInfo ci{};
        ci.cube_value=ctx[i*2];
        ci.owner=static_cast<CubeOwner>(ctx[i*2+1]);
        ci.jacoby=ci.beaver=true;
        alignas(64) float g[dcfn_v6::MAX_GLOB_DIM]{};
        bool race=false;
        int sid=dcfn_v6::classify_and_encode_v6(flip(b),b,race,g,nullptr,35,2);
        net->context(ci,g+87);
        dest[4*i]=static_cast<float>(sid);
        dest[4*i+1]=net->rank(b,net->owner(ci));
        dest[4*i+2]=net->strong(b,g+87);
        dest[4*i+3]=net->vnni ? net->delta<true>(b,g) : net->delta<false>(b,g);
    }
}
