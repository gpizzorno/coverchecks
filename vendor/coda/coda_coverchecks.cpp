// coda_coverchecks -- SNAP's CoDA (Yang, McAuley and Leskovec, WSDM 2014) through a driver of this project's (CoDA pilot,
// 2026-11-04; campaign C24, 2026-11-05). Built by scripts/build_coda.sh into the tools folder, and run by coverchecks/methods/coda.py.
//
// The library is the authors', unmodified: snap-adv/agmdirected.{h,cpp} (class TCoda) at SNAP commit 6924a03. This
// file replaces only their driver, examples/coda/coda.cpp, and differs from it in five ways:
//
//   -s:   the random seed. The stock driver fixes it at 10 (`TCoda CD(G, 10, 10)`), which is also this default.
//   -ks:  the K tried by held-out selection, as an explicit comma-separated list. The stock driver builds a
//         geometric list from -mc:, -xc: and -nc: and passes it to the same function this calls.
//   -cv:  `stock` reproduces the stock driver's call to TCoda::FindComsByCV, whose arguments are shifted by one
//         (StepAlpha lands in the integer EdgesForCV, StepBeta in StepAlpha): EdgesForCV = 0, alpha = 0.3,
//         beta = 0.3 during selection. `fixed` passes what the stock driver evidently meant: EdgesForCV = 100 (the
//         header's default, and the paper's "fewer than 100 edges" BIC rule, p. 327), alpha = -sa:, beta = -sb:.
//   -o:   one line per community, its out-members and in-members together. The stock driver writes the two in
//         separate files, each sorted and size-filtered on its own, so their lines do not correspond.
//   -ho:  one fit of held-out selection, for a cluster that runs each (K, hold-out set) as its own job: with -c: K
//         and -ho: i (0, 1 or 2), the driver fits K on hold-out set i, writes "#heldout K i likelihood" to -o:, and
//         stops. TCoda::FindComsByCV fits all three sets for every K in turn and keeps the K whose summed held-out
//         likelihood is largest; summing the jobs' lines applies the same rule. The set is FindComsByCV's own: i + 1
//         calls of the public TCoda::SetHoldOut draw the sets 0..i with the same function, from the same seed, in the
//         same order. What differs is the point of the random stream at which the fit begins, since the fits that
//         precede it inside FindComsByCV do not run here: the random fill and the node order are drawn afresh.
//         The fit is FindComsByCV's (threshold 0.05, at most 100 iterations, -sa: and -sb:: the fixed call).
//
// Everything after selection is the stock driver's: NeighborComInit, then MLEGradAscent with one thread or under
// 1,000 edges and MLEGradAscentParallel otherwise, then memberships at the threshold sqrt(1/N) that
// TCoda::GetCmtyVV uses. No size filter is applied here; the caller applies one to whichever node set it scores.

#include "Snap.h"
#include "agm.h"
#include "agmfast.h"
#include "agmdirected.h"

int main(int argc, char* argv[]) {
  Env = TEnv(argc, argv, TNotify::StdNotify);
  Env.PrepArgs(TStr::Fmt("coda_coverchecks. build: %s, %s. Time: %s", __TIME__, __DATE__, TExeTm::GetCurTm()));
  TExeTm ExeTm;
  Try
  const TStr InFNm = Env.GetIfArgPrefixStr("-i:", "", "Input edge list, one 'source<TAB>target' per line");
  const TStr OutFNm = Env.GetIfArgPrefixStr("-o:", "", "Output: one community per line, out-members and in-members");
  int OptComs = Env.GetIfArgPrefixInt("-c:", -1, "Number of communities (-1: held-out selection over -ks:)");
  const TStr KsStr = Env.GetIfArgPrefixStr("-ks:", "", "Comma-separated K for held-out selection");
  const int Seed = Env.GetIfArgPrefixInt("-s:", 10, "Random seed (the stock driver's is 10)");
  const int NumThreads = Env.GetIfArgPrefixInt("-nt:", 1, "Number of threads");
  const double StepAlpha = Env.GetIfArgPrefixFlt("-sa:", 0.05, "Alpha for backtracking line search");
  const double StepBeta = Env.GetIfArgPrefixFlt("-sb:", 0.3, "Beta for backtracking line search");
  const TStr CVMode = Env.GetIfArgPrefixStr("-cv:", "fixed", "Held-out selection call: stock or fixed");
  const int HoldOutSet = Env.GetIfArgPrefixInt("-ho:", -1, "One held-out fit: set 0, 1 or 2 at K = -c: (-1: off)");
  if (InFNm.Empty() || OutFNm.Empty()) { printf("-i: and -o: are required\n"); return 1; }
  if (CVMode != "stock" && CVMode != "fixed") { printf("-cv: must be stock or fixed\n"); return 1; }
  if (HoldOutSet > 2 || (HoldOutSet >= 0 && OptComs <= 0)) { printf("-ho: takes 0, 1 or 2, with -c: K\n"); return 1; }

#ifdef USE_OPENMP
  omp_set_num_threads(NumThreads);
#endif
  TIntStrH NIDNameH;
  PNGraph G = TAGMUtil::LoadEdgeListStr<PNGraph>(InFNm, NIDNameH);
  printf("Graph: %d Nodes %d Edges\n", G->GetNodes(), G->GetEdges());

  TCoda CD(G, 10, Seed);
  if (HoldOutSet >= 0) {
    // FindComsByCV's inner loop for one (K, set), at its hold-out fraction 0.1; it uses the held-out pairs only above
    // EdgesForCV = 100 edges, and BIC below, which this does not reproduce.
    if (G->GetEdges() <= 100) { printf("-ho: needs more than 100 edges\n"); return 1; }
    for (int i = 0; i <= HoldOutSet; i++) { CD.SetHoldOut(0.1); }
    TFltIntPrV NIdPhiV;
    TAGMFastUtil::GetNIdPhiV<PNGraph>(G, NIdPhiV);
    CD.NeighborComInit(NIdPhiV, OptComs);
    if (NumThreads == 1) {
      CD.MLEGradAscent(0.05, 10 * G->GetNodes(), "", StepAlpha, StepBeta);
    } else {
      CD.MLEGradAscentParallel(0.05, 100, NumThreads, "", StepAlpha, StepBeta);
    }
    double HOL = CD.LikelihoodHoldOut();
    HOL = HOL < 0 ? HOL : TFlt::Mn;
    FILE* FId = fopen(OutFNm.CStr(), "wt");
    fprintf(FId, "#heldout\t%d\t%d\t%.17g\n", OptComs, HoldOutSet, HOL);
    fclose(FId);
    printf("held-out likelihood K %d set %d: %.17g\n", OptComs, HoldOutSet, HOL);
    printf("\nrun time: %s (%s)\n", ExeTm.GetTmStr(), TSecTm::GetCurTm().GetTmStr().CStr());
    return 0;
  }
  if (OptComs == -1) {
    TStrV KsV;
    KsStr.SplitOnAllCh(',', KsV);
    TIntV ComsV;
    for (int i = 0; i < KsV.Len(); i++) { ComsV.Add(KsV[i].GetInt()); }
    if (ComsV.Empty()) { printf("-ks: is required when -c: is -1\n"); return 1; }
    printf("finding number of communities (%s)\n", CVMode.CStr());
    if (CVMode == "stock") {
      OptComs = CD.FindComsByCV(ComsV, 0.1, NumThreads, "", 0, 0.3, 0.3);
    } else {
      OptComs = CD.FindComsByCV(ComsV, 0.1, NumThreads, "", 100, StepAlpha, StepBeta);
    }
  }
  printf("selected K %d\n", OptComs);

  CD.NeighborComInit(OptComs);
  if (NumThreads == 1 || G->GetEdges() < 1000) {
    CD.MLEGradAscent(0.0001, 1000 * G->GetNodes(), "", StepAlpha, StepBeta);
  } else {
    CD.MLEGradAscentParallel(0.0001, 1000, NumThreads, "", StepAlpha, StepBeta);
  }

  const double Thres = sqrt(1.0 / G->GetNodes());
  FILE* FId = fopen(OutFNm.CStr(), "wt");
  fprintf(FId, "#K\t%d\n", OptComs);
  for (int c = 0; c < CD.GetNumComs(); c++) {
    TIntFltH InOutH, OutH, InH;
    CD.GetNIDValH(InOutH, OutH, InH, c, Thres);
    fprintf(FId, "out");
    for (int u = 0; u < OutH.Len(); u++) { fprintf(FId, "\t%s", NIDNameH.GetDat(OutH.GetKey(u)).CStr()); }
    fprintf(FId, "\nin");
    for (int u = 0; u < InH.Len(); u++) { fprintf(FId, "\t%s", NIDNameH.GetDat(InH.GetKey(u)).CStr()); }
    fprintf(FId, "\n");
  }
  fclose(FId);
  Catch
  printf("\nrun time: %s (%s)\n", ExeTm.GetTmStr(), TSecTm::GetCurTm().GetTmStr().CStr());
  return 0;
}
