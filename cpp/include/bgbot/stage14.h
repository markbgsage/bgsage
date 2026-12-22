// SPDX-License-Identifier: MPL-2.0
// Included inside namespace bgbot after the direct evaluation types.
// Search-only networks trained for unlimited play. One immutable set per engine.
#pragma once
namespace stage14 {
using namespace dcfn_v6;

struct Search {
    SharedStem screen, residual, sieve;
    PackedLinearInt8 mix;
    alignas(64) float output[48];
    struct PackedScreen {
        alignas(64) int16_t rows[811][128];
        alignas(64) int16_t gains[64];
        float unit;
    } regular, singles;
    alignas(64) float score[64], readout[128];
    float race_value[24][31];
    float bias;
    PackedLinearInt8 proj, up[3], down[3];
    bool vnni = has_avx_vnni_runtime();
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
        auto stem = [&](SharedStem& s, int size, int globals) {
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
        sieve.compile();
        layer(mix,128,96);
        get(output,48);
        stem(residual,256,110);
        residual.compile();
        layer(proj,256,128);
        for (int i=0;i<3;++i) {
            layer(up[i],128,384);
            layer(down[i],192,128);
        }
        get(readout,128);
        get(&bias,1);
        // PubEval's race score is a sum over points. The checker on the bar keeps
        // the board from counting as won.
        Board b{};
        b[25]=1;
        const double none=PubEval::score_candidate(b,true);
        for (int i=0;i<24;++i) for (int n=-15;n<=15;++n) {
            b[i+1]=n;
            race_value[i][n+15]=float(PubEval::score_candidate(b,true)-none);
            b[i+1]=0;
        }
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

    // The networks know unlimited play only. A match position is shortlisted as an
    // unlimited one with the cube in the same place.
    static CubeInfo unlimited(const CubeInfo& ci) {
        if (ci.is_money()) return ci;
        CubeInfo money{};
        money.owner = ci.owner;
        money.cube_value = ci.owner==CubeOwner::CENTERED ? 1 : 2;
        return money;
    }

    // Whether a gammon is worth far more or far less at this score than in unlimited play.
    static bool unusual_gammons(const CubeInfo& ci) {
        if (ci.is_money()) return false;
        struct Known { int key = -1; bool unusual = false; };
        static thread_local Known known[256];
        const int key = ci.match.away1<<20 | ci.match.away2<<12 | std::min(ci.cube_value,1024)<<1 | int(ci.match.is_crawford);
        Known& slot = known[unsigned(key)*2654435761u>>24];
        if (slot.key!=key) {
            const auto psi = dcfn_detail::universal_payoff_psi20(ci);
            slot = {key,std::max(std::abs(psi[4]-1),std::abs(psi[6]-1))>.6f};
        }
        return slot.unusual;
    }

    static int owner(const CubeInfo& ci) {
        return ci.owner==CubeOwner::CENTERED ? 0 : ci.owner==CubeOwner::PLAYER ? 1 : 2;
    }

    void pack(PackedScreen& packed, bool win_only) {
        auto& rows = packed.rows;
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
        // One sum of eight 16-bit products and gains fits 32 bits. gated_sum scales by four.
        float peak=0;
        for (int j=0;j<64;++j) peak=std::max(peak,std::abs(scale[j]*scale[j+64]*score[j]));
        for (int j=0;j<64;++j) packed.gains[j]=int16_t(std::lround(scale[j]*scale[j+64]*score[j]/peak*8192));
        packed.unit=peak*(32768.f/4/8192);
    }

    static float gated_sum(const PackedScreen& packed, const int16_t* a) {
#if defined(BGBOT_DCFN_AVX2)
        auto v=_mm256_setzero_si256();
        for (int j=0;j<64;j+=16) {
            auto x=_mm256_max_epi16(_mm256_load_si256((const __m256i*)(a+j)),_mm256_setzero_si256());
            x=_mm256_slli_epi16(_mm256_min_epi16(x,_mm256_set1_epi16(8191)),2);
            auto y=_mm256_mulhrs_epi16(x,_mm256_load_si256((const __m256i*)(a+64+j)));
            v=_mm256_add_epi32(v,_mm256_madd_epi16(y,_mm256_load_si256((const __m256i*)(packed.gains+j))));
        }
        return packed.unit*sum(_mm256_cvtepi32_ps(v));
#else
        float v=0;
        for (int j=0;j<64;++j) v+=float(((4*std::clamp<int>(a[j],0,8191)*a[j+64]+(1<<14))>>15)*packed.gains[j]);
        return packed.unit*v;
#endif
    }

    // Sieve values of `n` boards from their gated stem outputs.
    template<bool V>
    void sieve_values(const float* h,int n,float* out) const {
        alignas(64) float a[MAX_SIEVED*96], row_scale[MAX_SIEVED];
        alignas(64) uint8_t buf[MAX_SIEVED*128];
        if (n==1) UnifiedDcfnV6::matvec_int8_1row<false,V>(mix,h,buf,a);
        else UnifiedDcfnV6::run_linear_int8_batch<false,V>(mix,h,128,n,buf,row_scale,a,96);
        for (int i=0;i<n;++i) {
            const float* u=a+96*i;
#if defined(BGBOT_DCFN_AVX2)
            __m256 v=_mm256_setzero_ps();
            for (int j=0;j<48;j+=8) {
                auto x=_mm256_max_ps(_mm256_setzero_ps(),_mm256_load_ps(u+j));
                v=_mm256_fmadd_ps(_mm256_mul_ps(x,_mm256_load_ps(u+j+48)),_mm256_load_ps(output+j),v);
            }
            out[i]=sum(v);
#else
            out[i]=0;
            for (int j=0;j<48;++j) out[i]+=std::max(0.f,u[j])*u[j+48]*output[j];
#endif
        }
    }

    static constexpr int MAX_SIEVED = 32;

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
    float delta(const int32_t* acc) const {
        alignas(64) float h[512],z[128],y[128];
        alignas(64) uint8_t buf[512];
        residual.values(acc,h);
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

    template<class Move>
    void refine(std::vector<Move>& moves,const CubeInfo& ci) const {
        // The close-play network predicts regular equity. Keep the fitted
        // win-only values for both ranking and reporting under singles rules.
        if (ci.singles_only()) return;
        if (moves.size()<2 || moves[0].equity-moves[1].equity>threshold) return;
        alignas(64) float g[MAX_GLOB_DIM];
        alignas(64) int32_t acc[finalists][512];
        StemInputs in[finalists];
        float changes[finalists]{};
        int n=0;
        float total=0;
        while (n<std::min(finalists,int(moves.size())) && moves[0].equity-moves[n].equity<=threshold) {
            const auto& post=moves[n].board;
            bool race=false;
            CheckerHalves halves;
            split_checkers(post,halves);
            if (classify_and_encode_v6(halves,race,g,nullptr,35,2)>=29) return;
            context(ci,g+87);
            in[n].set_board(post);
            in[n].set_glob(g,CONT_GLOB_DIM);
            // The finalists share most of their points.
            residual.accumulators(in[n],acc[n],n ? in : nullptr,acc[0]);
            changes[n]=vnni ? delta<true>(acc[n]) : delta<false>(acc[n]);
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

// Picks the moves worth a full evaluation. The screen reads every move and the
// sieve those the screen leaves close; a move stays when the sieve puts it near the
// best one in any of the cube states it will be valued in. Both start from the
// position's own accumulators, so a move costs only the points it changes. In races
// PubEval alone orders the moves well enough.
struct Shortlist {
    // Moves within `margin` of the best one, at most `keep`, by the screen and then by the sieve.
    // The screen alone decides when `margin` is zero.
    struct Rule { float screen_margin; int screen_keep; float margin; int keep; };
    // Money, match, backgame and race positions, and match scores with unusual gammon
    // values, which the networks do not know. Races use only `keep`.
    using Rules = Rule[5];
    static constexpr int max_states = 4;

    const Search& nets;
    const Search::PackedScreen& packed;
    Rule rule;                                // the widest of `state_rule`
    bool race;
    int n_states = 0;
    Rule state_rule[max_states];
    uint32_t members[max_states]{};           // which of the caller's cube states share each one
    uint64_t id;
    StemInputs from;
    alignas(64) int16_t screen[128];
    alignas(64) int32_t sieve[max_states][256];

    // `cis` are the cube states the moves will be valued in, seen by the mover.
    Shortlist(const Search& nets_, const Board& board, const CubeInfo* cis, int n, bool race_, bool backgame, const Rules& rules)
        : nets(nets_), packed(cis[0].singles_only() ? nets_.singles : nets_.regular), race(race_) {
        const auto rule_for = [&](const CubeInfo& ci) {
            return rules[race ? 3 : backgame ? 2 : ci.is_money() ? 0 : Search::unusual_gammons(ci) ? 4 : 1];
        };
        const CubeInfo* first = std::find_if(cis,cis+n-1,[](const CubeInfo& ci) { return ci.cube_value>0; });
        rule = rule_for(*first);
        static std::atomic<uint64_t> last{0};
        id = last.fetch_add(1,std::memory_order_relaxed)+1;
        from.set_board(board);
        if (race) return;
        // Where the sieve decides, the screen takes the cube as centred, so what a cube
        // state keeps does not depend on the others it is valued with.
        int cube = Search::owner(*first);
        if (rule.margin>0) {
            cube = 0;
            alignas(64) float seen[max_states][24], ctx[24];
            for (int i=0;i<n;++i) {
                if (cis[i].cube_value<=0) continue;
                const Rule r = rule_for(cis[i]);
                std::fill_n(ctx,24,0.f);
                Search::context(Search::unlimited(cis[i]),ctx);
                int k = 0;
                while (k<n_states && (state_rule[k].margin!=r.margin || std::memcmp(seen[k],ctx,sizeof(ctx)))) ++k;
                if (k==max_states) k = max_states-1; // no caller has this many
                if (k==n_states) {
                    std::copy_n(ctx,24,seen[k]);
                    from.set_glob(ctx,24);
                    state_rule[k] = r;
                    if (r.margin>rule.margin) rule = r;
                    nets.sieve.accumulators(from,sieve[n_states++]);
                }
                members[k] |= 1u<<i;
            }
        }
        std::copy_n(packed.rows[808+cube],128,screen);
        for (int g=0;g<StemInputs::GROUPS;++g) {
            const auto* row=packed.rows[StemInputs::row_base(g)+from.token[g]];
            for (int j=0;j<128;++j) screen[j]+=row[j];
        }
    }

    // The moves of a position change the same few points over and over. Each change is
    // built once per position and thread. One roll moves at most four checkers, so a point
    // has at most eight new counts, and there are at most 204 changes with the bars and
    // the checkers borne off.
    template<int N>
    struct Changes {
        static constexpr int CAPACITY = 256;
        uint64_t owner = 0;
        int n = 0;
        uint16_t at[StemInputs::GROUPS][32];     // 1 + index into the rows below
        alignas(64) int16_t rows[CAPACITY][N];
    };

    template<int N>
    Changes<N>& changes() const {
        static thread_local std::unique_ptr<Changes<N>> tls;
        if (!tls) tls = std::make_unique<Changes<N>>();
        if (tls->owner!=id) {
            tls->owner = id;
            tls->n = 0;
            std::memset(tls->at,0,sizeof(tls->at));
        }
        return *tls;
    }

    template<int N>
    const int16_t* change(Changes<N>& c, int g, int token) const {
        uint16_t& at = c.at[g][token];
        if (!at) {
            if (c.n==Changes<N>::CAPACITY) throw std::logic_error("Stage 14 moves are not one roll away");
            at = uint16_t(++c.n);
            int16_t* dst = c.rows[at-1];
            if constexpr (N==128) {
                const int row = StemInputs::row_base(g);
                const int16_t *add = packed.rows[row+token], *sub = packed.rows[row+from.token[g]];
                for (int j=0;j<N;++j) dst[j] = int16_t(add[j]-sub[j]);
            } else {
                nets.sieve.change_row(g,from.token[g],token,dst);
            }
        }
        return c.rows[at-1];
    }

    // dst = start + the rows of every group `in` changes.
    template<int N>
    void add_changes(Changes<N>& c, const StemInputs& in, const int16_t* start, int16_t* dst) const {
        const int16_t* row[StemInputs::GROUPS];
        int n = 0;
        for (uint32_t m=StemInputs::changed(in.token,from.token);m;m&=m-1) {
            const int g=dcfn_v4::ctz32(m);
            row[n++] = change(c,g,in.token[g]);
        }
#if defined(BGBOT_DCFN_AVX2)
        for (int j=0;j<N;j+=128) {
            const auto load = [&](const int16_t* p, int i) { return _mm256_load_si256((const __m256i*)(p+j+i)); };
            __m256i a0=load(start,0), a1=load(start,16), a2=load(start,32), a3=load(start,48);
            __m256i a4=load(start,64), a5=load(start,80), a6=load(start,96), a7=load(start,112);
            for (int k=0;k<n;++k) {
                a0=_mm256_adds_epi16(a0,load(row[k],0)); a1=_mm256_adds_epi16(a1,load(row[k],16));
                a2=_mm256_adds_epi16(a2,load(row[k],32)); a3=_mm256_adds_epi16(a3,load(row[k],48));
                a4=_mm256_adds_epi16(a4,load(row[k],64)); a5=_mm256_adds_epi16(a5,load(row[k],80));
                a6=_mm256_adds_epi16(a6,load(row[k],96)); a7=_mm256_adds_epi16(a7,load(row[k],112));
            }
            const auto store = [&](int i, __m256i v) { _mm256_store_si256((__m256i*)(dst+j+i),v); };
            store(0,a0); store(16,a1); store(32,a2); store(48,a3);
            store(64,a4); store(80,a5); store(96,a6); store(112,a7);
        }
#else
        std::copy_n(start,N,dst);
        for (int k=0;k<n;++k)
            for (int j=0;j<N;++j) dst[j]=int16_t(std::clamp(dst[j]+row[k][j],-32768,32767));
#endif
    }

    // `states`, when given, receives the cube states that keep each move: bit i for cis[i].
    void operator()(std::vector<Board>& moves, std::vector<uint32_t>* states = nullptr) const {
        const int n = int(moves.size());
        if (states) states->assign(n,~0u);
        if (n<2) return;
        auto* order = dcfn_detail::filter_scores(n);
        StemInputs in = from;
        if (race) {
            if (n<=rule.keep) return;
            if (states) states->resize(rule.keep);
            for (int i=0;i<n;++i) {
                in.set_board(moves[i]);
                float value = in.token[26]==15 ? 1e30f : 0;
                for (uint32_t m=StemInputs::changed(in.token,from.token)&0xffffff;m;m&=m-1) {
                    const int g=dcfn_v4::ctz32(m);
                    value += nets.race_value[g][in.token[g]]-nets.race_value[g][from.token[g]];
                }
                order[i] = {-value,i};
            }
            std::partial_sort(order,order+rule.keep,order+n);
            keep(moves,order,rule.keep);
            return;
        }
        auto& known = changes<128>();
        double best = 1e30;
        for (int i=0;i<n;++i) {
            alignas(64) int16_t acc[128];
            in.set_board(moves[i]);
            add_changes(known,in,screen,acc);
            order[i] = {-Search::gated_sum(packed,acc),i};
            best = std::min(best,order[i].first);
        }
        // Survivors of the screen, best first when there are too many.
        int m = int(std::partition(order,order+n,[&](const auto& x){ return x.first<=best+rule.screen_margin; })-order);
        if (m>rule.screen_keep) {
            std::partial_sort(order,order+rule.screen_keep,order+m);
            m = rule.screen_keep;
        }
        if (states) states->resize(m);
        if (m==1 || rule.margin==0) { keep(moves,order,m); return; }
        std::sort(order,order+m,[](const auto& a,const auto& b){ return a.second<b.second; });
        // What a move changes is the same in every cube state.
        constexpr int MAX = Search::MAX_SIEVED;
        alignas(64) static constexpr int16_t zero[256]{};
        alignas(64) int16_t moved[MAX][256];
        alignas(64) float h[MAX*128], value[MAX];
        auto& moved_rows = changes<256>();
        for (int k=0;k<m;++k) {
            in.set_board(moves[order[k].second]);
            add_changes(moved_rows,in,zero,moved[k]);
        }
        // Generation order, so that the masks line up with the moves returned.
        uint32_t kept[MAX]{};
        for (int s=0;s<n_states;++s) {
            for (int k=0;k<m;++k) nets.sieve.gate(sieve[s],moved[k],h+128*k);
            if (nets.vnni) nets.sieve_values<true>(h,m,value); else nets.sieve_values<false>(h,m,value);
            const Rule& own = state_rule[s];
            // Leave out what a narrower rule than the shared one would not have sieved.
            for (int k=0;k<m;++k) if (order[k].first>best+own.screen_margin) value[k]=-1e30f;
            const float floor = *std::max_element(value,value+m)-own.margin;
            for (int k=0;k<m;++k) {
                if (value[k]<floor) continue;
                int better = 0;
                for (int q=0;q<m;++q) better += value[q]>value[k] || (value[q]==value[k] && q<k);
                if (better<own.keep) kept[k] |= members[s];
            }
        }
        int k = 0;
        for (int i=0;i<m;++i) {
            if (!kept[i]) continue;
            moves[k] = moves[order[i].second];
            if (states) (*states)[k] = kept[i];
            ++k;
        }
        moves.resize(k);
        if (states) states->resize(k);
    }

    // The first k moves of `order`, in generation order so that ties resolve the same way.
    static void keep(std::vector<Board>& moves, std::pair<double,int>* order, int k) {
        std::sort(order,order+k,[](const auto& a,const auto& b){ return a.second<b.second; });
        for (int j=0;j<k;++j) moves[j] = moves[order[j].second];
        moves.resize(k);
    }
};

// Fitted on the benchmark PRs: the narrowest rules that keep every PR within 0.15 of
// evaluating the moves the old filters passed, at each level.
// Order: money, match, backgame, race, match with unusual gammon values.
// The moves of a position whose value is reported or averaged at the root.
inline constexpr Shortlist::Rules leaf_rule =
    {{.35f,16,.04f,4}, {.525f,16,.075f,7}, {9,32,.2f,16}, {0,0,0,16}, {.9f,16,.2f,12}};
// The moves inside a deeper search.
inline constexpr Shortlist::Rules deep_rule =
    {{.03f,2,0,2}, {.05f,3,0,3}, {9,32,.4f,20}, {0,0,0,8}, {.3f,6,0,6}};
// The moves of a rollout trial.
inline constexpr Shortlist::Rules rollout_rule =
    {{.35f,16,.04f,4}, {.525f,16,.06f,6}, {9,32,.25f,16}, {0,0,0,8}, {.9f,16,.2f,12}};
// The moves of a 1-ply choice.
inline constexpr Shortlist::Rules root_rule =
    {{.35f,16,.12f,8}, {.525f,16,.18f,12}, {.7f,16,.24f,16}, {0,0,0,16}, {.9f,16,.3f,16}};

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
    if (can_double(ci)) {
        dcfn_detail::choose_double(cd,ci);
    } else {
        cd.should_double = false;
        cd.should_take = true;
        cd.optimal_equity = cd.equity_nd;
    }
    cd.is_beaver = can_double(ci) && can_beaver(ci) && cd.equity_dt<0 &&
        (cd.is_beaver || other.is_beaver);
    cd.outcomes_optimal = !cd.should_double ? cd.outcomes_nd :
        cd.should_take ? cd.outcomes_dt : dcfn_detail::pass_outcomes(ci);
}

} // namespace stage14
