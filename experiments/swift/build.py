"""Overlay the experiment in a disposable source copy. Production files stay untouched."""
from pathlib import Path
import shutil
import subprocess
import sys
import pybind11

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]/"cpp"
DST = HERE/"local"/"src"
BUILD = HERE/"local"/"build"


def change(text,before,after):
    if text.count(before)!=1:
        raise ValueError(before)
    return text.replace(before,after)


def edit(text):
    text = change(text,"class DirectCubefulEngine {",'#include "swift.h"\nclass DirectCubefulEngine {')
    # Restrict root screening to the new top-choice API. Full analytical calls
    # still return every move and preserve all force-board behavior.
    a = text.index("    std::vector<DirectMoveEval> eval_checker_1ply_v6(")
    b = text.index("    struct V6LazyCubePack",a)
    orig = text[a:b]
    root = change(orig,"bool with_outcomes) const","bool with_outcomes, bool choose=false) const")
    root = change(root,"        const int n = static_cast<int>(tls_cands.size());","""
        auto* player = choose ? swift::model() : nullptr;
        if (player && dcfn_v6::classify_v6_regime(flip(mover_board),mover_board,35,2)>=25)
            player=nullptr;
        if (player) player->filter(tls_cands,mover_ci,player->root);
        const int n = static_cast<int>(tls_cands.size());""")
    root = change(root,"        const float best_eq = out[0].equity;","""
        if (player) player->refine(out,mover_ci);
        const float best_eq = out[0].equity;""")
    text = text[:a]+root+text[b:]
    text = change(text,"    DirectCubefulEngine() = default;","""
    DirectCubefulEngine() = default;
    Board swift_pick(const Board& b,int d1,int d2,const CubeInfo& ci) const {
        auto moves=eval_checker_1ply_v6(b,d1,d2,ci,false,true);
        return moves.empty() ? b : moves[0].board;
    }""")
    # Stage-specific shortlists. Leave race and special backgame paths alone.
    text = change(text,"            const int n_cand = static_cast<int>(tls_cands.size());\n            if (n_cand == 0) {\n                st.roll_no_moves", """
            auto* scout = is_v6_ && st.is_money && !st.pre_race &&
                st.v6_pinned_regime20<13 ? swift::model() : nullptr;
            if (scout) scout->filter(tls_cands,aci_in[0],is_root_fixed ? scout->leaf : scout->deep,is_root_fixed ? 2 : 3);
            const int n_cand = static_cast<int>(tls_cands.size());
            if (n_cand == 0) {
                st.roll_no_moves""")
    text = change(text,"if (use_pubeval && n_cand > 5)","if (!scout && use_pubeval && n_cand > 5)")
    for board,owner,guard,limit in [
        ("loc_raw","roller_ci","!rb.pre_race && rb.root_regime20 < 13","leaf"),
        ("tls_cands","cis[0]","!backgame && !pre_race","rollout")]:
        needle = f"const int n_raw = static_cast<int>({board}.size());"
        text = change(text,needle,f"""if ({guard} && {owner}.is_money() && swift::model())
                    swift::model()->filter({board},{owner},swift::model()->{limit},2);
                """+needle)
    return text


def write(path,text):
    if not path.exists() or path.read_text(encoding="utf8",errors="replace")!=text:
        path.write_text(text,encoding="utf8")


def build():
    for name in ("src","include","pybind"):
        shutil.copytree(SRC/name,DST/name,dirs_exist_ok=True,
            ignore=lambda p,files:[s for s in ("bindings.cpp","direct_cubeful.h","CLAUDE.md") if s in files])
    header = Path("include/bgbot/direct_cubeful.h")
    write(DST/header,edit((SRC/header).read_text(encoding="utf8")))
    shutil.copy2(HERE/"swift.h",DST/header.parent/"swift.h")
    py = Path("pybind/bindings.cpp")
    anchor = '        .def("checker_play_fast",'
    write(DST/py,change((SRC/py).read_text(encoding="utf8"),anchor,"""
        .def("swift_pick", [](const DirectCubefulEngine& eng, const Board& b,
                int d1,int d2,int cube,int owner) {
            CubeInfo ci{};
            ci.cube_value=cube;
            ci.owner=owner==0 ? CubeOwner::CENTERED : owner==1 ? CubeOwner::PLAYER : CubeOwner::OPPONENT;
            ci.jacoby=true;
            ci.beaver=true;
            return eng.swift_pick(b,d1,d2,ci);
        })
"""+anchor))
    shutil.copy2(SRC/"CMakeLists_cpu.txt",DST/"CMakeLists.txt")
    subprocess.run(["cmake","-S",DST,"-B",BUILD,"-G","Ninja","-DBGBOT_BUILD_APPS=OFF",
        "-DCMAKE_BUILD_TYPE=Release","-DPYTHON_EXECUTABLE="+sys.executable,
        "-Dpybind11_DIR="+pybind11.get_cmake_dir()],check=True)
    subprocess.run(["cmake","--build",BUILD,"--parallel","8"],check=True)


if __name__=="__main__":
    build()
