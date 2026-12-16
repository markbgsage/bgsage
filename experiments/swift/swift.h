// SPDX-License-Identifier: MPL-2.0
// Included in namespace bgbot inside an isolated AVX2 build.
namespace swift {
using namespace dcfn_v6;

inline int option(const char* name, int fallback) {
    const char* value = std::getenv(name);
    return value ? std::atoi(value) : fallback;
}

struct Model {
    SharedStemFp16 screen, residual, sieve;
    PackedLinearInt8 mix;
    alignas(64) float output[48];
    int enhanced = option("SWIFT_ENHANCED",1);
    bool absolute = option("SWIFT_ABS",0)!=0;
    alignas(64) int16_t rows[811][128];
    alignas(64) float gains[64];
    alignas(64) float score[64], readout[128];
    float bias;
    PackedLinearInt8 proj, up[3], down[3];
    bool vnni = has_avx_vnni_runtime();
    int root = option("SWIFT_ROOT",10);
    int leaf = option("SWIFT_LEAF",6);
    int deep = option("SWIFT_DEEP",3);
    int rollout = option("SWIFT_RO",6);
    int finalists = option("SWIFT_FINAL",3);
    float scale = option("SWIFT_SCALE",100)*.01f;
    float threshold = option("SWIFT_GAP",45)*.001f;

    explicit Model(const std::string& dir) {
        std::ifstream f;
        f.exceptions(std::ios::badbit | std::ios::failbit);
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
        f.open(dir+"/screen1.bin",std::ios::binary);
        stem(screen,64,23);
        get(score,64);
        f.close();
        pack();
        if (enhanced) {
            f.open(dir+"/sieve2.bin",std::ios::binary);
            stem(sieve,128,23);
            layer(mix,128,96);
            get(output,48);
            f.close();
        }
        f.open(dir+(absolute ? "/absolute2.bin" : "/residual2.bin"),std::ios::binary);
        stem(residual,256,110);
        layer(proj,256,128);
        for (int i=0;i<3;++i) {
            layer(up[i],128,384);
            layer(down[i],192,128);
        }
        get(readout,128);
        get(&bias,1);
    }

    static float sum(__m256 v) {
        auto a = _mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
        a = _mm_hadd_ps(a,a);
        return _mm_cvtss_f32(_mm_hadd_ps(a,a));
    }

    static void context(const CubeInfo& mover, float* dst) {
        const auto opp = flip_cube_perspective(mover);
        dcfn_v4::encode_ctx23(opp,can_double(opp),dcfn_detail::universal_payoff_psi20,dst);
    }

    static int owner(const CubeInfo& ci) {
        return ci.owner==CubeOwner::CENTERED ? 0 : ci.owner==CubeOwner::PLAYER ? 1 : 2;
    }

    void pack() {
        // A separate scale per channel, bounded by one row per point, up to
        // four bar/off rows and the largest possible bias. Leave rounding room.
        alignas(64) float ctx_bias[3][128], scale[128];
        for (int i=0;i<3;++i) {
            CubeInfo ci{};
            ci.cube_value=i==0 ? 1 : 2;
            ci.owner=i==0 ? CubeOwner::CENTERED : i==1 ? CubeOwner::PLAYER : CubeOwner::OPPONENT;
            ci.jacoby=ci.beaver=true;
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

    inline float rank(const Board& b, int ow) const {
        __m256i a[8];
        for (int j=0;j<8;++j) a[j]=_mm256_load_si256((const __m256i*)(rows[808+ow]+16*j));
        auto add=[&](int idx){
            const auto* w=reinterpret_cast<const __m256i*>(rows[idx]);
            for (int j=0;j<8;++j) a[j]=_mm256_add_epi16(a[j],_mm256_load_si256(w+j));
        };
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
    }

    float strong(const Board& post, const float* ctx) const {
        alignas(64) float h[128],a[96];
        alignas(64) uint8_t buf[128];
        sieve.compute_h0_direct(post,ctx,h);
        if (vnni) UnifiedDcfnV6::matvec_int8_1row<false,true>(mix,h,buf,a);
        else UnifiedDcfnV6::matvec_int8_1row<false,false>(mix,h,buf,a);
        __m256 v=_mm256_setzero_ps();
        for (int j=0;j<48;j+=8) {
            auto x=_mm256_max_ps(_mm256_setzero_ps(),_mm256_load_ps(a+j));
            v=_mm256_fmadd_ps(_mm256_mul_ps(x,_mm256_load_ps(a+j+48)),_mm256_load_ps(output+j),v);
        }
        return sum(v);
    }

    void filter(std::vector<Board>& moves, const CubeInfo& ci, int k, int stage=1) const {
        if (k<=0 || moves.size()<=size_t(k)) return;
        alignas(64) float ctx[23];
        if (enhanced>=stage) context(ci,ctx);
        auto* values = dcfn_detail::filter_scores(moves.size());
        const bool use_strong=enhanced>=stage;
        for (int i=0;i<int(moves.size());++i)
            values[i] = {-(use_strong ? strong(moves[i],ctx) : rank(moves[i],owner(ci))),i};
        std::partial_sort(values,values+k,values+moves.size());
        // Keep generation order to preserve deterministic tie handling.
        std::sort(values,values+k,[](auto a,auto b){return a.second<b.second;});
        for (int j=0;j<k;++j) moves[j]=moves[values[j].second];
        moves.resize(k);
    }

    static void silu(float* h,int n) {
        for (int i=0;i<n;i+=8) {
            auto x=_mm256_load_ps(h+i);
            auto e=dcfn_v4::UnifiedDcfnV4::fast_exp256_neg(
                _mm256_or_ps(x,_mm256_set1_ps(-0.f)));
            auto d=_mm256_add_ps(_mm256_set1_ps(1.f),e);
            auto num=_mm256_blendv_ps(_mm256_set1_ps(1.f),e,x);
            _mm256_store_ps(h+i,_mm256_mul_ps(_mm256_mul_ps(x,_mm256_div_ps(num,d)),_mm256_load_ps(h+n+i)));
        }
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
            __m256 a=_mm256_setzero_ps(),b=a;
            for (int i=0;i<128;i+=8) {
                auto t=_mm256_load_ps(z+i);
                a=_mm256_add_ps(a,t);
                b=_mm256_fmadd_ps(t,t,b);
            }
            float m=sum(a)/128;
            float inv=1.f/std::sqrt(std::max(0.f,sum(b)/128-m*m)+1.e-5f);
            for (int i=0;i<128;++i) y[i]=(z[i]-m)*inv;
            N::matvec_int8_1row<false,V>(up[j],y,buf,h);
            silu(h,192);
            N::matvec_int8_1row<true,V>(down[j],h,buf,z);
        }
        __m256 a=_mm256_setzero_ps();
        for (int i=0;i<128;i+=8)
            a=_mm256_fmadd_ps(_mm256_load_ps(z+i),_mm256_load_ps(readout+i),a);
        return (absolute ? 1.f : .05f)*(sum(a)+bias);
    }

    void refine(std::vector<DirectMoveEval>& moves,const CubeInfo& ci) const {
        if (finalists<2 || moves.size()<2 || moves[0].equity-moves[1].equity>threshold) return;
        alignas(64) float g[MAX_GLOB_DIM];
        float changes[8]{};
        int n=0;
        float total=0;
        while (n<std::min({8,finalists,int(moves.size())}) && moves[0].equity-moves[n].equity<=threshold) {
            const auto& post=moves[n].board;
            bool race=false;
            if (classify_and_encode_v6(flip(post),post,race,g,nullptr,35,2)>=29) return;
            context(ci,g+87);
            changes[n]=vnni ? delta<true>(post,g) : delta<false>(post,g);
            if (absolute) changes[n]-=moves[n].equity;
            total+=changes[n++];
        }
        for (int i=0;i<n;++i)
            moves[i].equity+=std::clamp(scale*(changes[i]-total/n),-.025f,.025f);
        std::sort(moves.begin(),moves.begin()+n,[](auto& a,auto& b) {
            if (a.equity!=b.equity) return a.equity>b.equity;
            return a.board<b.board;
        });
    }
};

inline const Model* model() {
    static const auto ptr=[]()->std::unique_ptr<Model> {
        const char* dir=std::getenv("SWIFT_DIR");
        return dir ? std::make_unique<Model>(dir) : nullptr;
    }();
    return ptr.get();
}
} // namespace swift
