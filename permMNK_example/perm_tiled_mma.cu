/*
  constexpr int kBlockSize = 32;
  dim3 block(kBlockSize);
  dim3 grid(1, 1);

  perm_tiled_mma<128, 128, 32, kBlockSize><<<grid, block>>>(
      (__half *)C, (const __half *)A, (const __half *)B, m, n, k);
*/

template <int kTileM, int kTileN, int kTileK, int kBlockSize>
__global__ void perm_tiled_mma(__half *Cptr, const __half *Aptr,
                               const __half *Bptr, int m, int n, int k) {
  int tid_in_block = threadIdx.x;
  int i_tile_n = blockIdx.x;
  int i_tile_m = blockIdx.y;

  Tensor A = make_tensor(make_gmem_ptr(Aptr), make_shape(m, k),
                         make_stride(k, Int<1>{}));
  Tensor B = make_tensor(make_gmem_ptr(Bptr), make_shape(n, k),
                         make_stride(k, Int<1>{}));
  Tensor C = make_tensor(make_gmem_ptr(Cptr), make_shape(m, n),
                         make_stride(n, Int<1>{}));

  Tensor gA = local_tile(A, make_tile(Int<kTileM>{}, Int<kTileK>{}),
                         make_coord(i_tile_m, _));
  Tensor gB = local_tile(B, make_tile(Int<kTileN>{}, Int<kTileK>{}),
                         make_coord(i_tile_n, _));
  Tensor gC = local_tile(C, make_tile(Int<kTileM>{}, Int<kTileN>{}),
                         make_coord(i_tile_m, i_tile_n));

  __shared__ __half shm_data[kTileM * kTileK + kTileN * kTileK];

  using SmemLayoutAtom = decltype(
      make_layout(make_shape(Int<8>{}, Int<kTileK>{}),
                  make_stride(Int<kTileK>{}, Int<1>{})));
  using SmemLayoutA = decltype(
      tile_to_shape(SmemLayoutAtom{},
                    make_shape(Int<kTileM>{}, Int<kTileK>{})));
  using SmemLayoutB = decltype(
      tile_to_shape(SmemLayoutAtom{},
                    make_shape(Int<kTileN>{}, Int<kTileK>{})));

  __half *Ashm = shm_data;
  __half *Bshm = shm_data + cute::cosize(SmemLayoutA{});

  // shared memory
  auto sA = make_tensor(make_smem_ptr(Ashm), SmemLayoutA{});  // (kTileM, kTileK, kStage)
  auto sB = make_tensor(make_smem_ptr(Bshm), SmemLayoutB{});  // (kTileN, kTileK, kStage)

  using mma_op = SM80_16x8x16_F16F16F16F16_TN;
  using mma_traits = MMA_Traits<mma_op>;
  using mma_atom = MMA_Atom<mma_traits>;

  static constexpr int kMmaEURepeatM = 1;
  static constexpr int kMmaEURepeatN = 1;
  static constexpr int kMmaEURepeatK = 1;

  using mma_atom_shape = mma_traits::Shape_MNK;
  static constexpr int kMmaPM = 16;  // 32
  static constexpr int kMmaPN = 16;  // 32
  static constexpr int kMmaPK = 16;  // 16

  using MMA_EU_RepeatT = decltype(
      make_layout(make_shape(Int<kMmaEURepeatM>{},
                             Int<kMmaEURepeatN>{},
                             Int<kMmaEURepeatK>{})));

  // using MMA_P_T = Tile<Int<kMmaPM>, Int<kMmaPN>, Int<kMmaPK>>;
  using MMA_P_T = Tile<Int<kMmaPM>,
                       Layout<Shape<_2, _8, _2>, Stride<_1, _4, _2>>,
                       Int<kMmaPK>>;

  using MMA = decltype(make_tiled_mma(mma_atom{}, MMA_EU_RepeatT{}, MMA_P_T{}));

  MMA tiled_mma;
  auto thr_mma = tiled_mma.get_slice(tid_in_block);
  auto tCrA = thr_mma.partition_fragment_A(gA(_, _, 0));  // (MMA, MMA_M, MMA_K)
  auto tCrB = thr_mma.partition_fragment_B(gB(_, _, 0));  // (MMA, MMA_N, MMA_K)
  auto tCrC = thr_mma.partition_fragment_C(gC);           // (MMA, MMA_M, MMA_N)

  if (cute::thread0()) {
    print("tiled mma-huxi: \n");
    print_latex(tiled_mma);
  }

  // fill zero for accumulator
  clear(tCrC);

  // shared memory to register copy
  using s2r_copy_op = SM75_U32x4_LDSM_N;
  using s2r_copy_traits = Copy_Traits<s2r_copy_op>;
  using S2RCopyAtomA = Copy_Atom<s2r_copy_traits, __half>;
  using S2RCopyAtomB = Copy_Atom<s2r_copy_traits, __half>;

  using g2s_copy_op = SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>;
  using g2s_copy_traits = Copy_Traits<g2s_copy_op>;
  using g2s_copy_atom = Copy_Atom<g2s_copy_traits, __half>;

  using G2SCopyA = decltype(
      make_tiled_copy(g2s_copy_atom{},
                      make_layout(make_shape(Int<(kBlockSize / (kTileK / 8))>{},
                                             Int<kTileK / 8>{}),
                                  make_stride(Int<kTileK / 8>{}, Int<1>{})),
                      make_layout(make_shape(Int<1>{}, Int<8>{}))));
  using G2SCopyB = G2SCopyA;

  // gmem -cp.async-> shm -ldmatrix-> reg
  auto s2r_tiled_copy_a = make_tiled_copy_A(S2RCopyAtomA{}, tiled_mma);
  auto s2r_thr_copy_a = s2r_tiled_copy_a.get_slice(tid_in_block);
  auto tAsA = s2r_thr_copy_a.partition_S(sA);        // ? (CPY, CPY_M, CPY_K, kStage)
  auto tCrA_view = s2r_thr_copy_a.retile_D(tCrA);    // ? (CPY, CPY_M, CPY_K)

  auto s2r_tiled_copy_b = make_tiled_copy_B(S2RCopyAtomB{}, tiled_mma);
  auto s2r_thr_copy_b = s2r_tiled_copy_b.get_slice(tid_in_block);
  auto tBsB = s2r_thr_copy_b.partition_S(sB);        // ? (CPY, CPY_M, CPY_K, kStage)
  auto tCrB_view = s2r_thr_copy_b.retile_D(tCrB);    // ? (CPY, CPY_M, CPY_K)

  G2SCopyA g2s_tiled_copy_a;
  auto g2s_thr_copy_a = g2s_tiled_copy_a.get_slice(tid_in_block);
  auto tAgA_copy = g2s_thr_copy_a.partition_S(gA);  // (CPY, CPY_M, CPY_K, k)
  auto tAsA_copy = g2s_thr_copy_a.partition_D(sA);  // (CPY, CPY_M, CPY_K, kStage)

  G2SCopyB g2s_tiled_copy_b;
  auto g2s_thr_copy_b = g2s_tiled_copy_b.get_slice(tid_in_block);
  auto tBgB_copy = g2s_thr_copy_b.partition_S(gB);  // (CPY, CPY_N, CPY_K, k)
  auto tBsB_copy = g2s_thr_copy_b.partition_D(sB);  // (CPY, CPY_N, CPY_K, kStage)

  // only consider 1 tile-k for test
  int i_tile_k = 0;

  cute::copy(g2s_tiled_copy_a, tAgA_copy(_, _, _, i_tile_k), tAsA_copy);
  cute::copy(g2s_tiled_copy_b, tBgB_copy(_, _, _, i_tile_k), tBsB_copy);
  cp_async_fence();
  cp_async_wait<0>();
  __syncthreads();

  int nk = size<2>(tCrA);
  // smem -> reg
  cute::copy(s2r_tiled_copy_a, tAsA, tCrA_view);
  cute::copy(s2r_tiled_copy_b, tBsB, tCrB_view);
#pragma unroll
  for (int ik = 0; ik < nk; ++ik) {
    cute::gemm(tiled_mma, tCrC, tCrA(_, _, ik), tCrB(_, _, ik), tCrC);
  }

  if (cute::thread0()) {
    print("tCrC: \n");
    print_tensor(tCrC);
  }
}
