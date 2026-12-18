// SPDX-License-Identifier: MPL-2.0
// Included inside namespace bgbot after the direct evaluation types.
// Search-only networks trained for unlimited play. One immutable set per engine.
#pragma once
namespace stage14 {
using namespace dcfn_v6;

struct Search {
    SharedStemFp16 screen, residual, sieve;
    PackedLinearInt8 mix;
    alignas(64) float output[48];
    struct PackedScreen {
        alignas(64) int16_t rows[811][128];
        alignas(64) float gains[64];
    } regular, singles;
    alignas(64) float score[64], readout[128];
    float bias;
    PackedLinearInt8 proj, up[3], down[3];
    bool vnni = has_avx_vnni_runtime();
    static constexpr int root = 12, leaf = 8, deep = 2, rollout = 6;
    static constexpr int finalists = 3;
    static constexpr float scale = 40 * .01f, threshold = 45 * .001f;

    explicit Search(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f || f.tellg() != std::streampos(1863116))
            throw std::runtime_error("Invalid Stage 14 weight file: " + path);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f.seekg(0);
        uint32_t header[2];
        f.read(reinterpret_cast<char*>(header), sizeof(header));
        if (header[0] != 0x53343153u || header[1] != 1)
            throw std::runtime_error("Expected S14S version 1: " + path);
        auto get = [&](auto* dst, int n) {
            f.read(reinterpret_cast<char*>(dst), n*sizeof(*dst));
        };
        auto stem = [&](SharedStemFp16& s, int size, int globals) {
            s.S=size;
            s.S2=2*size;
            s.glob_dim=globals;
            s.E_808.allocate(808*s.S2);
            s.W_glob.allocate(globals*s.S2);
            s.b_stem.allocate(s.S2);
            get(s.E_808.ptr,808*s.S2);
            get(s.W_glob.ptr,globals*s.S2);
            get(s.b_stem.ptr,s.S2);
        };
        auto layer = [&](PackedLinearInt8& dst, int k, int m) {
            std::vector<int8_t> q(k*m);
            std::vector<float> s(m), b(m);
            get(q.data(),k*m);
            get(s.data(),m);
            get(b.data(),m);
            dst.pack_from_i8_km(k,m,q.data(),s.data(),b.data());
        };
        stem(screen,64,23);
        get(score,64);
        pack(regular, false);
        pack(singles, true);
        stem(sieve,128,23);
        layer(mix,128,96);
        get(output,48);
        stem(residual,256,110);
        layer(proj,256,128);
        for (int i=0;i<3;++i) {
            layer(up[i],128,384);
            layer(down[i],192,128);
        }
        get(readout,128);
        get(&bias,1);
    }

#if defined(BGBOT_DCFN_AVX2)
    static float sum(__m256 v) {
        auto a = _mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
        a = _mm_hadd_ps(a,a);
        return _mm_cvtss_f32(_mm_hadd_ps(a,a));
    }

#endif
    static void context(const CubeInfo& mover, float* dst) {
        const auto opp = flip_cube_perspective(mover);
        dcfn_v4::encode_ctx23(opp,can_double(opp),dcfn_detail::universal_payoff_psi20,dst);
    }

    static int owner(const CubeInfo& ci) {
        return ci.owner==CubeOwner::CENTERED ? 0 : ci.owner==CubeOwner::PLAYER ? 1 : 2;
    }

    void pack(PackedScreen& packed, bool win_only) {
        auto& [rows, gains] = packed;
        // A separate scale per channel, bounded by one row per point, up to
        // four bar/off rows and the largest possible bias. Leave rounding room.
        alignas(64) float ctx_bias[3][128], scale[128];
        for (int i=0;i<3;++i) {
            CubeInfo ci{};
            // A search node shares its candidate set across ND, take and
            // beaver. Screen with one neutral singles context regardless of
            // which branch is first. Keep regular quantization unchanged.
            if (win_only) {
                ci.gammonless = Gammonless::Fitted;
            } else {
                ci.cube_value=i==0 ? 1 : 2;
                ci.owner=i==0 ? CubeOwner::CENTERED : i==1 ? CubeOwner::PLAYER : CubeOwner::OPPONENT;
                ci.jacoby=ci.beaver=true;
            }
            alignas(64) float ctx[23];
            context(ci,ctx);

            for (int j=0;j<128;++j) {
                float s=screen.b_stem.ptr[j];
                for (int k=0;k<23;++k) s+=ctx[k]*fp16_to_fp32_scalar(screen.W_glob.ptr[k*128+j]);
                ctx_bias[i][j]=s;
            }
        }
        for (int j=0;j<128;++j) {
            float bound=std::max({std::abs(ctx_bias[0][j]),std::abs(ctx_bias[1][j]),std::abs(ctx_bias[2][j])});
            for (int start=0;start<808;) {
                int end=start+(start<744 ? 31 : 16);
                float peak=0;
                for (;start<end;++start)
                    peak=std::max(peak,std::abs(fp16_to_fp32_scalar(screen.E_808.ptr[start*128+j])));
                bound+=peak;
            }
            scale[j]=std::max(bound,1.e-6f)/32700.f;
            for (int i=0;i<808;++i)
                rows[i][j]=int16_t(std::round(fp16_to_fp32_scalar(screen.E_808.ptr[i*128+j])/scale[j]));
            for (int i=0;i<3;++i) rows[808+i][j]=int16_t(std::round(ctx_bias[i][j]/scale[j]));
        }
        for (int j=0;j<64;++j) gains[j]=scale[j]*scale[j+64]*score[j];
    }

    inline float rank(const Board& b, const PackedScreen& packed, int ow) const {
        const auto& rows = packed.rows;
        const auto& gains = packed.gains;
#if defined(BGBOT_DCFN_AVX2)
        __m256i a[8];
        for (int j=0;j<8;++j) a[j]=_mm256_load_si256((const __m256i*)(rows[808+ow]+16*j));
        auto add=[&](int idx){
            const auto* w=reinterpret_cast<const __m256i*>(rows[idx]);
            for (int j=0;j<8;++j) a[j]=_mm256_add_epi16(a[j],_mm256_load_si256(w+j));
        };
#else
        int a[128];
        std::copy_n(rows[808+ow],128,a);
        auto add = [&](int idx) {
            for (int j=0;j<128;++j) a[j]+=rows[idx][j];
        };
#endif
        int p=15-b[25],o=15-b[0];
        for (int i=0;i<24;++i) {
            const int count=b[i+1];
            p-=std::max(0,count);
            o+=std::min(0,count);
            add(31*i+15+std::clamp(count,-15,15));
        }
        add(744+std::clamp(b[25],0,15));
        add(760+std::clamp(b[0],0,15));
        add(776+std::clamp(p,0,15));
        add(792+std::clamp(o,0,15));
#if defined(BGBOT_DCFN_AVX2)
        auto v=_mm256_setzero_ps();
        for (int j=0;j<4;++j) {
            auto x=_mm256_max_epi16(a[j],_mm256_setzero_si256());
            auto lo=_mm256_mullo_epi16(x,a[j+4]), hi=_mm256_mulhi_epi16(x,a[j+4]);
            auto left=_mm256_unpacklo_epi16(lo,hi),right=_mm256_unpackhi_epi16(lo,hi);
            auto l=_mm256_cvtepi32_ps(_mm256_permute2x128_si256(left,right,0x20));
            auto r=_mm256_cvtepi32_ps(_mm256_permute2x128_si256(left,right,0x31));
            v=_mm256_fmadd_ps(l,_mm256_load_ps(gains+16*j),v);
            v=_mm256_fmadd_ps(r,_mm256_load_ps(gains+16*j+8),v);
        }
        return sum(v);
#else
        float v=0;
        for (int j=0;j<64;++j) v+=std::max(0,a[j])*a[j+64]*gains[j];
        return v;
#endif
    }

    float strong(const Board& post, const float* ctx) const {
        alignas(64) float h[128],a[96];
        alignas(64) uint8_t buf[128];
        sieve.compute_h0_direct(post,ctx,h);
        if (vnni) UnifiedDcfnV6::matvec_int8_1row<false,true>(mix,h,buf,a);
        else UnifiedDcfnV6::matvec_int8_1row<false,false>(mix,h,buf,a);
#if defined(BGBOT_DCFN_AVX2)
        __m256 v=_mm256_setzero_ps();
        for (int j=0;j<48;j+=8) {
            auto x=_mm256_max_ps(_mm256_setzero_ps(),_mm256_load_ps(a+j));
            v=_mm256_fmadd_ps(_mm256_mul_ps(x,_mm256_load_ps(a+j+48)),_mm256_load_ps(output+j),v);
        }
        return sum(v);
#else
        float v=0;
        for (int j=0;j<48;++j) v+=std::max(0.f,a[j])*a[j+48]*output[j];
        return v;
#endif
    }

    void filter(std::vector<Board>& moves, const CubeInfo& ci, int k, bool use_strong=false) const {
        if (k<=0 || moves.size()<=size_t(k)) return;
        alignas(64) float ctx[23];
        const auto& packed = ci.singles_only() ? singles : regular;
        if (use_strong) context(ci,ctx);
        auto* values = dcfn_detail::filter_scores(moves.size());
        for (int i=0;i<int(moves.size());++i)
            values[i] = {-(use_strong ? strong(moves[i],ctx) : rank(moves[i],packed,owner(ci))),i};
        std::partial_sort(values,values+k,values+moves.size());
        // Keep generation order to preserve deterministic tie handling.
        std::sort(values,values+k,[](auto a,auto b){return a.second<b.second;});
        for (int j=0;j<k;++j) moves[j]=moves[values[j].second];
        moves.resize(k);
    }

    static void silu(float* h,int n) {
#if defined(BGBOT_DCFN_AVX2)
        for (int i=0;i<n;i+=8) {
            auto x=_mm256_load_ps(h+i);
            auto e=dcfn_v4::UnifiedDcfnV4::fast_exp256_neg(
                _mm256_or_ps(x,_mm256_set1_ps(-0.f)));
            auto d=_mm256_add_ps(_mm256_set1_ps(1.f),e);
            auto num=_mm256_blendv_ps(_mm256_set1_ps(1.f),e,x);
            _mm256_store_ps(h+i,_mm256_mul_ps(_mm256_mul_ps(x,_mm256_div_ps(num,d)),_mm256_load_ps(h+n+i)));
        }
#else
        for (int i=0;i<n;++i) h[i]=h[i]*h[n+i]/(1.f+std::exp(-h[i]));
#endif
    }

    template<bool V>
    float delta(const Board& post,const float* g) const {
        alignas(64) float h[512],z[128],y[128];
        alignas(64) uint8_t buf[512];
        residual.compute_preact(post,g,h);
        silu(h,256);
        using N = UnifiedDcfnV6;
        N::matvec_int8_1row<false,V>(proj,h,buf,z);
        for (int j=0;j<3;++j) {
#if defined(BGBOT_DCFN_AVX2)
            __m256 a=_mm256_setzero_ps(),b=a;
            for (int i=0;i<128;i+=8) {
                auto t=_mm256_load_ps(z+i);
                a=_mm256_add_ps(a,t);
                b=_mm256_fmadd_ps(t,t,b);
            }
            float m=sum(a)/128, ms=sum(b)/128;
#else
            float m=0, ms=0;
            for (float x : z) { m+=x; ms+=x*x; }
            m/=128; ms/=128;
#endif
            float inv=1.f/std::sqrt(std::max(0.f,ms-m*m)+1.e-5f);
            for (int i=0;i<128;++i) y[i]=(z[i]-m)*inv;
            N::matvec_int8_1row<false,V>(up[j],y,buf,h);
            silu(h,192);
            N::matvec_int8_1row<true,V>(down[j],h,buf,z);
        }
#if defined(BGBOT_DCFN_AVX2)
        __m256 a=_mm256_setzero_ps();
        for (int i=0;i<128;i+=8)
            a=_mm256_fmadd_ps(_mm256_load_ps(z+i),_mm256_load_ps(readout+i),a);
        return sum(a)+bias;
#else
        float result=bias;
        for (int i=0;i<128;++i) result+=z[i]*readout[i];
        return result;
#endif
    }

    void refine(std::vector<DirectMoveEval>& moves,const CubeInfo& ci) const {
        // The close-play network predicts regular equity. Keep the fitted
        // win-only values for both ranking and reporting under singles rules.
        if (ci.singles_only()) return;
        if (moves.size()<2 || moves[0].equity-moves[1].equity>threshold) return;
        alignas(64) float g[MAX_GLOB_DIM];
        float changes[finalists]{};
        int n=0;
        float total=0;
        while (n<std::min(finalists,int(moves.size())) && moves[0].equity-moves[n].equity<=threshold) {
            const auto& post=moves[n].board;
            bool race=false;
            if (classify_and_encode_v6(flip(post),post,race,g,nullptr,35,2)>=29) return;
            context(ci,g+87);
            changes[n]=vnni ? delta<true>(post,g) : delta<false>(post,g);
            changes[n]-=moves[n].equity;
            total+=changes[n++];
        }
        for (int i=0;i<n;++i)
            moves[i].equity+=std::clamp(scale*(changes[i]-total/n),-.025f,.025f);
        std::sort(moves.begin(),moves.end(),[](auto& a,auto& b) {
            if (a.equity!=b.equity) return a.equity>b.equity;
            return a.board<b.board;
        });
    }
};

// Combine only final root estimates. Interior search and rollout trials
// must retain their original depths, candidate filters and variance reduction.
template <size_t N>
inline void blend(std::array<float,N>& dst, const std::array<float,N>& src, float w) {
    for (size_t i=0;i<N;++i) dst[i] += w*(src[i]-dst[i]);
}

// At gammonless roots the two estimates may prefer different responses.
// Blend in each branch's own units before the receiver chooses take or beaver.
struct CubeEstimate {
    float value[3]{};
    CubefulOutcomes outcomes[3]{};
    std::array<float,5> probs{};

    void mix(int branch, float& eq, CubefulOutcomes& out, float weight) const {
        eq += weight*(value[branch]-eq);
        blend(out.p,outcomes[branch].p,weight);
    }
};

inline void blend_moves(std::vector<DirectMoveEval>& moves,
                        const std::vector<DirectMoveEval>& other, float w) {
    for (auto& m : moves) {
        auto it = std::find_if(other.begin(),other.end(),[&](const auto& x){ return x.board==m.board; });
        if (it==other.end()) throw std::logic_error("Stage 14 candidate mismatch");
        m.equity += w*(it->equity-m.equity);
        m.std_error *= 1-w;
        blend(m.outcomes.p,it->outcomes.p,w);
        blend(m.probs,it->probs,w);
        m.cubeless_equity += w*(it->cubeless_equity-m.cubeless_equity);
    }
    std::stable_sort(moves.begin(),moves.end(),[](const auto& a,const auto& b){
        return a.equity>b.equity;
    });
    for (auto& m : moves) m.equity_diff=m.equity-moves.front().equity;
}

inline void blend_cube(DirectCubeDecision& cd, const DirectCubeDecision& other,
                       const CubeInfo& ci, float w) {
    cd.equity_nd += w*(other.equity_nd-cd.equity_nd);
    cd.equity_dt += w*(other.equity_dt-cd.equity_dt);
    cd.equity_nd_se *= 1-w;
    cd.equity_dt_se *= 1-w;
    cd.equity_double_gap_se *= 1-w;
    blend(cd.probs,other.probs,w);
    cd.cubeless_equity += w*(other.cubeless_equity-cd.cubeless_equity);
    blend(cd.outcomes_nd.p,other.outcomes_nd.p,w);
    blend(cd.outcomes_dt.p,other.outcomes_dt.p,w);
    const float offer = std::min(cd.equity_dp,cd.equity_dt);
    cd.should_double = can_double(ci) && offer>cd.equity_nd;
    cd.should_take = !can_double(ci) || cd.equity_dt<=cd.equity_dp;
    cd.is_beaver = can_double(ci) && can_beaver(ci) && cd.equity_dt<0 &&
        (cd.is_beaver || other.is_beaver);
    cd.optimal_equity = cd.should_double ? offer : cd.equity_nd;
    cd.outcomes_optimal = !cd.should_double ? cd.outcomes_nd :
        cd.should_take ? cd.outcomes_dt : dcfn_detail::pass_outcomes(ci);
}

} // namespace stage14
