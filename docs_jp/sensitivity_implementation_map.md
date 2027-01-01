# 感度・Hessian 実装マップ

[English edition](../docs/sensitivity_implementation_map.md)

共通 API では、メッシュを作る前に波種に応じて [Earth flattening transform（EFT）](public_api.md#eft-policies) の指数を決める。
球面 Layer-cake の物性微分は `api_eft_impl.hpp` で弾性定数と密度の倍率を用いて球面物性の微分に戻してから基底変換する。
界面移動に伴う物性評価点の半径変化も含める。Computer Programs in Seismology（CPS）の
速度補正を指定した場合は、得られた勾配と位相速度 Hessian に連鎖律を適用する。
あらかじめ EFT を適用したモデルでは、平面座標で微分する。

位相速度 c、群速度 U、H/V とその感度 dc/dp・dU/dp・d(H/V)/dp、
位相速度の Hessian d²c/dp² には複数の計算法がある。
ここでは、順計算、逆解析、検算でどの計算法を使うかを示す。

日付・旧コミット・性能数値を伴う段落は開発時の記録であり、現行版の性能保証ではない。
当時の診断スクリプトや詳細レポートの一部は研究アーカイブに保持されている。
公開版の利用方法は [共通API](public_api.md) と [低水準API](lowlevel_api.md)、
現在実行できる回帰試験は末尾の参照を使う。

## 分類の軸

機能として効いているのは **variational か否か** と **AD を何段重ねるか** の 2 つで、
残りは付随的な軸（モデル、縮約）。

### 変分法と直接法で必要な自動微分の段数

これが分類の要になる。variational 経路は 1 階微分を**閉形式**で持っているので、
同じ階数を得るのに AD が 1 段少なくて済む。

| 得たい階数 | variational | 生の伝播子 |
|---|---|---|
| 位相速度の勾配 (dc/dp) | 閉形式の変分勾配 | 伝播子の 1 階 AD と根の陰関数微分 |
| 群速度の勾配 (dU/dp) | `U=I₃/(c·I₁)` の 1 階 AD | `u_kernel_mode="full_ad"` では 2 段の入れ子 AD |
| 2 階 (d²c/dp²) | **AD 1 段** — 変分勾配をもう 1 階 AD。**O(L·N)** | **AD 2 段（nested）** — `HessianAD<N>`。**O(L·N²)** |

閉形式の変分勾配を微分するため、**「variational Hessian は
2 階なのに AD 1 段」**で計算できる。GRID の物性 Hessian はこの変分法を使う。

nested AD（AD 2 段）は、球面の弾性定数補間 GRID の界面 Hessian 行、
`u_kernel_mode="full_ad"` の dU/dp、LAYER_CAKE の `HessianAD<N>` Hessian などに使う。
U の**値**も full-AD だが、これは各レベル 1 回で全体の 0.1%。

微分の前に保存した解を確認する。[海底での残差に対する警告](public_api.md#seabed-residual-warnings)が
出た場合、モード番号を確認できても速度の精度は不確かである。
共通 API はこの解の微分を `bed_residual_exceeded` で拒否する。

### 海底での正規化

[重力なしの一様海水層](../docs/fluid_layers.md#matching-a-uniform-acoustic-ocean-at-the-seabed)では、
根探索中は試行速度ごとに正規化した残差 $F/S$ を ppm で評価する。
$S$ には海底の固体側の水平変位を全試行速度で一律に重み 0.6 で含める。
厳密な根では微分の項 $-F\,dS/S^2$ が消える。丸めた根では、海底の鉛直変位 $w$ と
法線応力 $T_{zz}$ がともに小さいと、この項が誤差を増幅することがある。

AD では $S$ を固定し、分子 $F=aT_{zz}+bw$ の海水側と固体側の物理量を微分する。
$dc/dp=-F_p/F_c$ の分子と分母を別々に計算するときも同じ倍精度の $S$ を使う。
微分用に根を Newton 法で微調整する際も、各反復の差分評価では同じ係数を使う。
これにより群速度感度と位相速度の Hessian が安定する。鉛直変位がゼロに近いと、
H/V とその感度には引き続き小さな誤差が大きく影響する。

等方性の媒質でも、剛性を一つずつ変えると等方性が崩れる場合がある。
このような微分で二つの鉛直波数が近接するときは、固体の 5 成分伝播行列と
4 成分の状態伝播行列の両方に行列指数関数を使う。この追加の判定は
重力なしの一様海水層の下での伝播に限る。同じ等方層でも、
位相速度の探索とエネルギー積分には従来のモード展開を使う。

### 付随する軸

| 軸 | 見分け方 |
|---|---|
| **モデル** | `layers, thicknesses, half_space` → **LAYER_CAKE**（固定層、外挿なし）<br>`depths, params, is_discontinuity` → **GRID**（node ベース、2ⁿ 分割して Neville 外挿） |
| **縮約** | 末尾 `_reduced` → 基底方向だけ seed。AD パス数が `n_nodes*6` から `P` へ |

`debug_*` は内訳を出す診断で、本番経路ではない。

### 埋まっていないマス（2026-08-11 埋まった）

上の表を実装に当てはめると、**GRID × variational × 1 階（dc/dp）だけが空だった**。

| | LAYER_CAKE | GRID |
|---|---|---|
| 1 階 variational | `compute_kernels_variational_layer_cake` | `compute_kernels_variational_grid` |
| 1 階 生の伝播子 | `compute_kernels_ad_layer_cake` | `compute_kernels_ad_grid` |
| 2 階 variational | `compute_hessian_variational_ad_rayleigh_layer_cake` / `_love_layer_cake` | `compute_hessian_variational_ad_*_grid[_reduced]` |
| 2 階 生の伝播子 | `compute_hessian_ad_layer_cake` | `compute_hessian_ad_grid`（固定レベル・平坦VTIの検算） |

**空きマスは `compute_kernels_variational_grid` で埋まった**。命名は
[命名規則](naming_convention.md) に従う。
中身は `..._grid_reduced` が返す `gradient_node` と同じ量で、単独公開できていなかった
だけだった。現在は勾配自身の level 間相対変化で停止する専用 1 階 loop で実装され、
`P=0` Hessian の空行列 norm を収束判定に流用しない。GRID で変分勾配が欲しいときに
Hessian 関数を副産物目的で呼ぶ必要は無い。

### GRID の root は direct dispersion が所有する（2026-08-26）

各 Romberg level の離散化 root $c_k$ は `compute_dispersion_romberg_levels`
が保持する。AD kernel、単独 variational kernel、full/reduced Hessian、界面深さの
外挿 gradient/Hessian は `phase_velocity_roots` と `phase_accepted_level` が渡された場合、
accepted prefix の外挿値を direct phase velocity と照合した後、この $c_k$ を残差検証して
直接使う。外挿後の $c$ から各 mesh で Newton/scan をやり直さない。
重力なしの一様海水層では、この確認に重み付き残差を使う。小さい残差だけでは
呼び出し側が渡した速度の精度を保証できないので、同じ解から得た各根と位相速度を
丸めたり変更したりせずに渡す。

これにより、順計算と微分で同じモードブランチ（mode branch）を使う。direct が Love0 を
選んだ既知点で、旧 variational の level-0 局所窓は Love0 を含まず Love1 を選んだ。
trace が短い、accepted phase が一致しない、または direct と同じ $|F|<0.1$ の残差契約を
満たさない場合は fail closed とし、別 root を勝手に探して継続しない。追加レベルでは
モードブランチの指定を必須とし、モード次数に従って根を求める。public caller は配列を継ぎ合わせず同じ
direct solution 由来の trace を渡す。`ForwardEngine` は `ModeSolution` 内でこの
provenance を保持する。trace API v1 は外挿開始 level 0 のみを受理し、通常 forward は
derivative 用の余分な refinement level を生成しない。詳細・評価回数・回帰条件は
[Rombergのroot trace契約](../docs/Romberg.md) と
`tests/python/test_variational_root_trace_consistency.py` を参照。

## 1 階: 感度カーネル

### 高水準 API の GRID 計算

全層が固体の GRID で H/V を省略すると、標準の `compute_kernels` は要求する勾配に応じて
[`api_impl.hpp`](../src/api_impl.hpp) で計算経路を選ぶ。収束判定と strict モードの扱いは
[GRID カーネルの細分化レベル](public_api.md#grid-kernel-levels)を参照。

| 要求 | 実装 | 使用するレベル |
|---|---|---|
| 位相速度のみ、弾性定数補間 | `computeKernelsVariationalGrid`。Rayleigh は台形積分、Love は解析積分 | 勾配独自の判定で `max_levels` まで |
| 位相速度のみ、速度補間 | `try_variational_grid_materials`。解析積分から速度ノードに射影 | 分散解の採用範囲 |
| 位相速度と群速度、両補間 | `try_variational_grid_materials`。群速度勾配は周波数 AD。Love は同時に得た位相速度勾配を再利用し、Rayleigh の位相速度勾配には解析積分を使う | 分散解の採用範囲 |
| 群速度のみ、両補間 | 既存の GRID 経路で `variational_frequency_ad` | 分散解の採用範囲 |

Rayleigh で `needs_rayleigh_derivative_fallback` が減衰層の下の伝播層や
波長に対して厚い層をいずれかのメッシュで検出すると、
`try_variational_grid_materials` は全レベルを従来の経路に切り替える。
[GRID 回帰テスト](../tests/python/test_grid_material_derivatives.py)では、Love 波と Rayleigh 波のそれぞれについて、
弾性定数補間と速度補間を試し、計算経路の切り替えも検証している。

### 低水準 API の関数

| binding | モデル | dc/dp | dU/dp | 外挿 |
|---|---|---|---|---|
| `compute_kernels_ad_grid` | GRID | **AD**（VTI ノードごとに6方向 `AutoDiffScalar<VectorXd>`、IFT `-dF/dp÷dF/dc`） | `u_kernel_mode`: `variational_frequency_ad`（既定、位相変分kernelを周波数1方向AD）/ `variational` / `full_ad` | 各レベルで計算 → Neville（`kernel_extrapolation` 既定 True） |
| `compute_kernels_ad_grid_velocity_iso` / `_vti` | GRID（速度基底） | 同上 | 同上 | 同上 |
| `compute_kernels_variational_layer_cake` | LAYER_CAKE | **変分（閉形式）** | `u_kernel_mode`: `variational_frequency_ad`（既定、位相変分kernelを周波数1方向AD）/ `variational`（dual, N-pass） | なし |
| `compute_kernels_ad_layer_cake` | LAYER_CAKE | full-AD | nested AD | なし |
| `compute_kernels_fd_layer_cake` | LAYER_CAKE | 有限差分 | 有限差分 | 参照用 |
| `compute_interface_kernels_variational_rayleigh_layer_cake` / `_love_layer_cake` | LAYER_CAKE | 界面カーネル K_d | — | なし |

弾性定数補間 GRID（球面・全層固体） では、`compute_kernels_ad_grid` の `Depth` 成分に、要求した c・U・Rayleigh 波の H/V の深さ微分が入る。これらは EFT を含めて自動微分する。表の U の手法指定は物性成分に適用する。

GRID の変分カーネル単独入口は `compute_kernels_variational_grid`
（上記「埋まっていないマス」参照、2026-08-11 に追加）。

LAYER_CAKE の `variational_frequency_ad` は Rayleigh の解析積分と Love の材料カーネルで
有効になる。Rayleigh の台形積分（fluidを含む）と Love の層厚成分は、数値整合性を
保つため旧 `variational` 経路へ成分単位でfallbackする。層厚・不連続面カーネルを
省略するのではない。

<a id="compliance"></a>

### 海底コンプライアンスの変分カーネル

[`disper26.lowlevel.compliance.compute_kernels_variational_layer_cake`](lowlevel_api.md#seabed-compliance)
は固体の位相速度カーネルと同じ変位固定のエネルギー微分密度 $\mathcal G_m$ を用いる。
海底のラグランジュ圧力 $p_b=-T_{zz}$ で規格化し、
$H_m=\mathcal G_m/p_b^2$、$L_s=-\partial_c R_s$、$L_f=\partial_c R_f$ とする。
角周波数を固定して連成条件 $R_s=R_f$ を微分すると、

$$
 K_{c,m}=\frac{H_m}{L_s+L_f},\qquad K_{R,m}=L_f K_{c,m},\qquad
 K_{\eta,m}=-k(K_{R,m}-R K_{c,m}/c).
$$

固定波数の強制応答では $H_m$ が感度となる。連成問題の固体側の傾きは
$L_s=2\omega^2 I_{3,s}/(c^3 p_b^2)$ で与える。有限層の状態方程式から二次形式を
積分し、半無限層は減衰部分空間上の Lyapunov 方程式で積分する。物性方向の AD は使わない。

無重力時は海水 1 層の解析式を使い、海水音速付近は級数で評価する。
外部重力波では $x=\log((g/(\omega c))^2-1)$ を保持し、
$R_f=\lambda R_s$ の根を剛体海底から $\lambda=1$ まで追う。
$K_x=H_m/(L_s c_x+R_{f,x})$、$K_c=c_x K_x$、$K_R=R_{f,x} K_x$ と計算すれば、
位相速度の丸めによる桁落ちを避けられる。条件数は分母の各項の絶対値の和を
分母の絶対値で割った量。根の分離は別にモード番号と分散関数の符号で検査する。

共通の[固体 P-SV 計算](../src/psv/solid/subspace.hpp)で変位と応力の積を積分する。
[流体の Cowling 近似](../src/psv/fluid/cowling.hpp)は海水中の背景重力を扱い、
[連成ソルバー](../src/psv/coupled/external_gravity.hpp)は海水荷重を増やしながら外部重力波の根を追う。
[保存する解](../src/psv/coupled/solution.hpp)では、物理的な分枝と対数座標を位相速度順のモード番号と区別する。
[P-SV のモード計数](../src/psv/mode_count.hpp)は、対応する Cowling 海洋モデルで
[海洋部分の計数](../src/psv/coupled/ocean_count.hpp)を使う。
[SH のモード計数](../src/sh/mode_count.hpp)は独立している。
一次の重力補正には、重力なしの平面 Layer-cake モデルでモードを確認した Rayleigh 波の解を使う。
[`compute_gravity_correction`](../src/gravity/correction.hpp) は有限層内で数値積分し、
群速度補正のために隣接周波数の解も求める。
[`compute_gravity_phase_correction`](../src/gravity/phase_correction.hpp) は保存した根と
同じ周波数の群速度を使い、群速度がなければ AD で求める。
[解析積分](../src/gravity/analytical.hpp)により、位相速度補正に再利用できる有限層ごとの係数と半無限層の係数を返す。

[Rayleigh 波の直接計算](../src/gravity/cowling_dispersion.hpp)では流体と固体の重力を個別に設定する。
C++ と [Python](../src/api_python.hpp) は対応可否の照会と計算で同じ[物性検査](../src/psv/coupled/cowling_common.hpp)を使う。
[アダプター](../src/cowling_rayleigh.hpp)が重力なしのモードと隣接モードを確認し、
[局所探索](../src/psv/coupled/cowling_rayleigh_local.hpp)が海の有無に応じた境界条件で根を求める。
得られた根で分散方程式を自動微分して、符号付きの群速度を求める。

コンプライアンスモジュールは[物性微分](../src/compliance/solid.hpp)と
[連成カーネルの組み立て](../src/compliance/kernels.hpp)を担う。
Python の新旧両方の関数名を[同じ実装](../src/compliance/bindings.hpp)に登録する。

#### 固体 Cowling 検証用カーネルの適用限界

[層を再分割する固体 Cowling カーネル](../src/validation/compliance/)は比較検証専用。
公開コンプライアンス計算と解析的な重力補正では使用しない。

* 等方半無限層で減衰率が近く、振幅の符号が逆の場合、体積ひずみの節付近で
  桁落ちが生じ、有限区間や半無限層全体で積分した $V_p$ 感度に影響し得る。
  また、せん断応力がゼロとなる海底で、丸め誤差によるわずかな残留応力から、
  ほぼゼロの $V_s$ 点感度に対して `Status::Mesh` が返ることがある。
* VTI 半無限層の深部では、本来ゼロに近い減衰の遅い成分の丸め誤差が、
  減衰の速い成分を上回り、`Status::Ready` でも点感度の相対誤差が大きくなり得る。
  また、状態の再構成時に桁落ちが生じると `Status::Numerical` が返ることがある。

こうした条件で検証の基準値に使う場合は、解析解または高精度計算と照合する。

### LAYER_CAKE kernel 経路のスイッチ

| kwarg | 既定 | 制御対象 |
|---|---|---|
| `compute_c` / `want_kernel_u` / `want_kernel_hv` | `True` | dc/dp, dU/dp, d(H/V)/dp。U/HVの未要求部分をゲートし、出力は0にする（dUには内部dc/dpが必要） |
| `u_kernel_mode` | `"variational_frequency_ad"` | dU/dp の解法。`"variational"` は旧parameter-width energy-integral AD |
| `compute_thickness` | `False` | 固定層厚の微分。Loveでは要求時に厚さ成分のみ旧経路を使う |
| `use_analytical` | `False` | Rayleigh層内積分。周波数ADは `True` の固体モデル、および重力を無視した表面流体層（`compute_thickness=False`）に対応 |

### GRID kernel 経路のスイッチ

`compute_kernels_ad_grid` の kwarg。**dc/dp・dU/dp・dHV/dp は同一の
AD パスの中で計算され、フラグは出力のゼロ埋めではなく計算自体をゲートする**。

| kwarg | 既定 | 制御対象 |
|---|---|---|
| `compute_c` / `want_kernel_u` / `want_kernel_hv` | `True` | **カーネル** dc/dp, dU/dp, d(H/V)/dp |
| `want_value_u` / `want_value_hv`（両方を同じ真偽値に設定。`phase_only` も有効） | `True` | **値** U, H/V（各レベルの nested full-AD 評価）。`False` は `want_kernel_u=want_kernel_hv=False` を要求する |
| `u_kernel_mode` | `"variational_frequency_ad"` | dU/dp の解法。旧energy-integral parameter ADは `"variational"`、nested ADは `"full_ad"`。非有限値は既存経路へfallback |
| `kernel_extrapolation` | `True` | カーネルを全レベルで計算して Neville 外挿するか |
| `adaptive_root_scan` | `True` | 根探索（過去の測定で5.8倍） |
| `phase_velocity_roots` | `None` | direct Romberg が選んだ level root。指定時は各 level の独立 root 探索を禁止し、残差不一致を例外にする |
| `phase_accepted_level` | `-1` | 根列を渡す場合は、同じ順計算が位相速度の外挿に採用した最終レベルを指定する。 |

**`want_value_u`/`want_value_hv` と `want_kernel_u`/`want_kernel_hv` は別物。**
律速しているのはカーネル側で、値の側ではない — 88 ノードの shallow grid での
実測（2026-08-11）:

| 構成 | s/datum | 落とした対象 |
|---|---:|---|
| `want_kernel_u=T, want_kernel_hv=T`（旧既定） | 6.833 | — |
| `want_kernel_u=F, want_kernel_hv=F` | 1.091 | **カーネル dU/dp, dHV/dp — 84%** |
| ＋ `want_value_u=want_value_hv=False`（`phase_only=True` でも指定可能） | 1.083 | 値 U, H/V — 0.1% |

`c` と dc/dp はどの構成でもビット一致。`kernel_extrapolation` は別途約 2 倍を占める
（研究アーカイブでの計測値: 外挿なし 0.1085 / あり 0.2020 s）が、dU の精度を
2e-4 → 1.6e-9 に上げているもの。

2026-08-20以降、dU-onlyでは `variational_frequency_ad` が位相変分カーネル
$K_p=dc/dp$ を
$dU/dp=U^2 d(\omega K_p/c^2)/d\omega$ でwidth-1 AD微分するため、群速度部分の
複雑度は $O(LP)$ から $O(L+P)$ になる。`compute_c=False` かつ
`want_kernel_hv=False` では幅$P$のAD model自体を生成しない。H/V kernelを要求した
場合はH/V部分のみ従来どおり幅$P$である。現在の検証は
`tests/python/test_u_kernel_frequency_variational_grid.py` と
`tests/python/test_u_kernel_frequency_variational_layer_cake.py` を参照。

## 2 階: Hessian

全層が固体の flat 弾性定数補間 GRID で、高水準 API の界面 Hessian 行には
[`interface_row_blocked`](../src/api_backend.hpp) を使う。伝播の陰関数微分で得た位相速度の
微分を使い、物性・界面深さを一度に最大 16 方向ずつ処理する。上記の Rayleigh の条件を満たすと
全レベルで動的な微分幅を使う経路に切り替える。球面の界面行には EFT を通した入れ子の AD を使う。

| binding | モデル | 実装 | 外挿 |
|---|---|---|---|
| `compute_hessian_ad_layer_cake` | LAYER_CAKE | full-AD `HessianAD<N>`（nested 2 階、O(L·N²)）。無印・`_full_ad`・`_reference` の3名が統合され、この1つが正名（2026-08-11、Rayleigh/Love とも動作確認済み） | なし |
| `compute_hessian_variational_ad_rayleigh_layer_cake` / `_love_layer_cake` | LAYER_CAKE | variational（変分勾配を 1 階 dual で微分、O(L·N)）。Love 側が本番実装 | なし |
| `compute_hessian_variational_fd_love_layer_cake` | LAYER_CAKE | 変分勾配の有限差分。O(L·N²)、参照用 | なし |
| `compute_hessian_variational_ad_rayleigh_grid` / `_love_grid` | GRID | variational（`grid_hessian.hpp`）。全ノード列 | あり |
| `..._rayleigh_grid_reduced` / `..._love_grid_reduced` | GRID | **基底縮約版**。`J` を受け取り基底方向だけ seed | あり |
| `compute_interface_hessian_row_ad_grid` | 弾性定数補間 GRID（Flat、または全層固体の球面モデル） | 入力深さに対する界面 Hessian 行（入れ子の前進 AD） | 固定レベル |
| `compute_interface_hessian_row_variational_ad_grid[_extrapolated]` | Flat の弾性定数補間 GRID | 界面 Hessian 行（variational） | 後者はあり |

旧 `_hybrid_love` / `_variational_love` / `debug_variational_love_hessian_breakdown`
は2026-08-11に削除済み（下記「Love の Hessian」参照）。

GRID の物性 Hessian は変分法を使う。平坦 VTI の固定レベル検算には `compute_hessian_ad_grid` を使える。

`_reduced` は node-VTI 単位ベクトルの代わりに基底 `J` を seed するので、AD パス数が
`n_nodes*6` から `P` に落ちる（528 → 約 19）。C++ 側は n_nodes*6 の正方 Hessian を
作らない。返すのは `gradient_node`（未射影、曲率補正に必要）と `hessian_reduced`。

### Love の Hessian は名前 4 つに対し実装 3 つ — hybrid 系は削除済み・検算用の履歴 (2026-08-11)

過去には `compute_phase_velocity_hessian_weakform_love`（本番）、
`_hybrid_love`（過渡実装、固有関数を AD 伝播子から回収する 2 段 nested AD、
O(L·N²)）、`_variational_love`（`_hybrid_love` への 8 行転送、実装を持たない
別名）、`_variational_fd_love`（勾配の有限差分、参照用）の 4 名に実装 3 つが
対応していた。`inversion/` からの使用がゼロで 研究アーカイブの
`diagnose_*` 5 本 + 研究アーカイブの `verify_hessian_taylor_random.py` のみだったため、
`_hybrid_love` とその別名 `_variational_love`・内訳診断
`debug_variational_love_hessian_breakdown` を削除し、7 本の呼び出し元を
更新した。判断の根拠（`77e566d`→`1de506a`→`2cdf53b` の履歴、
「hybrid は固有関数を AD 伝播子から取るため variational の利点を得ていない」
という分類）は研究アーカイブの履歴に基づく。公開版で使用する名前は
[命名規則](naming_convention.md) を参照。

現在の Love Hessian は canonical に 2 つ:
`compute_hessian_variational_ad_love_layer_cake`（本番、旧 `_weakform_love`。
IFT シードを `computeLoveIFTGradientFirstOrder` で作り、そのうえで
variational の Hessian を組む。`wf-love-seed-gradient` で `HessianAD<80>`
の完全 2 階 AD から置き換えた箇所で、10 層 Iso 1.45 → 0.079 ms）と
`compute_hessian_variational_fd_love_layer_cake`（勾配の FD、O(L·N²)、参照用、
旧 `_variational_fd_love`）。

ここでいう **Hybrid Hessianはチェック・デバッグ専用の歴史的経路**である。
Variational ADが安定するまでの実装確認ではFull ADとの比較に使ったが、
`inversion/`の本番経路には入れていない。物性 Hessian の役割は
「Variational ADを本番、Full ADを独立reference、必要に応じてVariational FDを
数値検算」とする。したがって、古いテストや履歴に残る`hybrid`という名前を
現行の推奨API・本番手法と解釈してはならない。

[命名規則](naming_convention.md) のとおり、`weakform` という語自体も
`variational` の同義語として退役している（実体は Takeuchi & Saito (1972) の
ラグランジアン停留性で、FEM の意味の弱形式ではない）。`0d89d0f`
"Rename WeakForm → VariationalFD for clarity" が過去に逆方向へ振り替えた
のがこの混乱の直接の原因だった。

`diagnose_prem_grid_love_layer_cake_bridge.py` はかつて4経路を比較して
いるように見えて実質3経路だった（`variational` と `hybrid` が同じ関数への
別名で、その2行は自分自身と比較していただけ）。この問題も `_hybrid_love`
削除で解消済み。

**`backend` 引数の既定が層で違う。** binding は `"dual"`（N-pass 参照実装）、
`ForwardEngine` は `"vector"`（ブロック化 vectorized、grid Rayleigh 3.4x）。
開発時の比較では結果は 3e-12 以内で一致した。この数値は研究アーカイブの
過去の比較記録であり、公開版での新たな測定値ではない。

## 同じ dc/dp が 2 実装ある — 本番と検算

Phase 1（`run_phase1`）は、物性に対する Jacobian と Hessian を変分法で求める。
`InterfaceShiftBasis` を使う場合は、界面の深さ勾配と Hessian 行も組み込む。
Flat の弾性定数補間 GRID では境界カーネル $K_d$ を使い、弾性定数補間 GRID（球面・全層固体） では、球面深さでの補間・EFT・分散方程式の根を各レベルで自動微分して外挿する。
座標系の選び方は[弾性定数補間 GRID の深さ座標](public_api.md#grid-depth-coordinates)を参照。

Phase 1 は波種・モードごとに元の周期を保持したまま周波数の昇順に根を追跡する。
同じワーカープールで各レベルの検証済みの根を使って微分し、観測順に結果を返す。
Hessian 用に追加した根は位相速度の補外には含めない。キャッシュの識別には
メッシュ、不連続面のフラグ、観測条件、探索設定、根の追跡方法を含める。
平坦・全層固体で直接射影が可能な場合、縮約した界面 Hessian 行は物性基底と
指定した界面の深さについて直接微分する。最後の列では界面の両ノードを一緒に動かす。
数値的に不安定になり得る条件では全成分を計算してから射影する。

Phase 3 では、LM の各評価で位相速度の補外に採用したレベルの根を使う。
平坦・全層固体では、単一レベルの場合も含め、物性と界面深さの両勾配に
解析的なエネルギー積分を用いる。球面、Rayleigh 波で副層の再分割が必要な場合や
減衰層の下に伝播域がある場合、群速度や H/V のカーネルを指定した場合は伝播 AD を使う。
ワーカープールは LM の実行ごとに作成し、各試行で最新のモデルと速度の初期値を渡す。
直線探索中は順問題だけを評価する。

```text
G_hess = gradient_log(model0, res["g_a_variational"])
J[i] = project_gradient(G_hess, basis, model=model0)
if "g_interface_depth" in res:
    J[i, basis.depth_parameter_index] = res["g_interface_depth"]
elif "g_variational_depth" in res:
    J[i, basis.depth_parameter_index] = res["g_variational_depth"]
if "g_a_ad" in res:
    G_kernel = gradient_log(model0, res["g_a_ad"])           # AD Romberg 経路
    ad_row = res.get("g_inv_kernel", project_gradient(G_kernel, basis, model=model0))
    consistency[i] = max|J[i] - ad_row| / scale              # 検算
```

物性勾配は `ad_kernel_every` で選んだ点で `compute_kernels_ad_grid` と突き合わせる。
球面ではこの呼び出しで得た `Depth` を本番の深さ勾配にも使う。
間引いた点では `consistency` を NaN とし、必要な球面深さ勾配を別途計算する。

コスト（shallow 24 点、逐次 1 点あたり、2026-08-11）:

| 段 | 実装 | ms/datum |
|---|---|---:|
| forward | `compute_dispersion_romberg` | 29 |
| Jacobian | AD 経路（dU/dp・dHV/dp off 後） | 733 |
| Hessian 増分 | variational `_reduced`（`gradient_node` 込み） | 36 |

**この測定では、本番の変分法は36 ms、検算のADは733 msだった。** 精度差は 2026-08-11 に
AD 側のバグを直して解消した（下記「原因は AD 経路に紛れ込んだ片側差分だった」）。
両者とも FD に対して 1e-08 級で並ぶ。

### 方針 (2026-08-11 決定・同日実施完了)

**実用は variational カーネル、AD は検証用。** 精度はもう理由ではなく、
**コスト**が理由だった（733 ms 対 36 ms）。AD 側は独立実装として検証に据えられる
状態になり、B1/B2/B3（下記「実用経路の切り替え」）として同日中に実施済み。

### 決着までの実測

`consistency` は 42 ラン 2805 点ぶんが 研究アーカイブの実行結果に保存済み。

| 分位 | consistency |
|---|---:|
| p50 | 5.9e-08 |
| p90 | 1.2e-06 |
| p99 | 5.2e-05 |
| 最悪 | **4.0e+00** |

p50 の 5.9e-08 は「両者が各自の精度限界まで一致」を意味する。AD 経路のカーネル自体の
打ち切り誤差が 1.7e-08 （研究アーカイブの精度評価） なので、これ以上は良くならない。
問題は裾だけ。

外れ値の正体は、消去法で絞った:

- **モードの読み飛ばしではない。** 最悪点 (consistency 4.0) の `rel_err` は 5.4e-11、
  `branch_confirmation` も `accepted`。根そのものは機械精度近くまで収束している。
  外れ値が孤立せず周期方向に滑らかな山を描くことも、飛びとは整合しない。
- **`c≈Vs` の条件数崖でもない。** 悪い点が層 Vs に近いとは限らず、良好点のほうが
  近い場合すらある。L1_10s では `|c-Vs|/c = 0.65` で無関係。
- **すべて 1 次オーバートーン（`branch=1`）。** 基本モードは事実上すべて健全。

有限差分を第三の基準に立てると、どちらが誤っているかが決まる (L1_10s, 18 基底方向):

| | FD との相対誤差 |
|---|---:|
| variational | **1e-08 級** |
| AD | **-3.85e-05（全方向で一様）** |

`consistency` の保存値 3.84e-05 と AD 誤差 3.849e-05 が一致する。つまり
**`consistency` はほぼそのまま AD 側の誤差を測っていた**。

### 原因は AD 経路に紛れ込んだ片側差分だった (2026-08-11 修正)

誤差は方向ごとにばらつかない。`g_AD/g_FD` の平均 0.999961511、**ばらつき 5.2e-07** —
単一のスカラーがずれている。`dc/dp = -F_p/F_c` の**分子だけ AD、分母は片側差分**
だったのが原因。しかも 2 つの評価が `NormalizationMode::Vertical` の別呼び出しで、
`Vertical` は走行中の `Y(0)` で割るため**ゲージが c 依存** (`s(c)·F(c)`)。根では
`F = 0` なので

```
dF/dc(計算値) ≈ s(c+ε)·F_c      dF_dp = s(c)·F_p   (同一 AD パス、一貫ゲージ)
→ 相対誤差 −(d ln s/dc)·ε が分母だけに乗る = 全方向一様なスカラー倍
```

オーバートーン限定なのは、節で `Y(0)` がゼロ近傍を通り `s` が急変するため。基本モードは
ゲージが緩やかなので目立たなかった。

**修正**: ゲージを `Provided` で固定し、`F_c` も幅 1 の AD (`ScalarADc`) で厳密に取る。
同じ形が `dU/dc` (full_ad・流体経路) と `dHV/dc` にもあり、計 3 か所を直した。

| ケース | 修正前 | 修正後 |
|---|---:|---:|
| L1_10s (問題の点) | −3.85e−05 | **1e−08 級** |
| L0_10s | −2.39e−08 | 1.6e−09 |
| `consistency` L1_10s | 3.84e−05 | **2.81e−11** |
| `consistency` L0_10s | 2.00e−08 | **6.53e−12** |
| AD/FD 比 (L1_10s) | 0.999961511 | **0.999999986** |

健全に見えていた基本モードも 2〜3 桁改善した。以前の「良さ」は**ゲージ誤差と片側差分
誤差が偶然打ち消し合っていた**もので、ゲージだけ直すと L0_10s は 2.4e−08 → 2.5e−06 と
悪化した (片方だけ直すのは危険という実例)。

### 否定された仮説 — 再検討しないこと

- **レベル数不足ではない。** `kernel_extra_levels` を実装してレベルを 4→5→6 と
  増やしたが**誤差は 3.85e−05 のまま完全に不変**、コストだけ 4 倍。収束次数も
  2.00〜2.03 で正常だった。この kwarg は削除済み。
- **モードの読み飛ばしではない。** 最悪点で `rel_err` 5.4e−11、
  `branch_confirmation` も accepted。
- **`c≈Vs` の条件数崖でもない。** L1_10s は `|c−Vs|/c = 0.65`。

### 残した片側差分 — Newton 反復のヤコビアン

`sensitivity_utils.hpp` と `grid_hessian.hpp` は
`df = (f(c+eps) − f(c))/eps` を Newton の勾配に使うだけで、**不正確なヤコビアンは
反復経路を変えるが不動点を動かさない**。根の精度は停止条件が決める。AD 化しても
精度は変わらず反復ごとにコストが増えるだけなので、意図的に残す。

設計上の FD (参照実装): `compute_kernels_fd_layer_cake`、
`compute_hessian_variational_fd_love_layer_cake`、
`FdDepthHessianBackend`。

死んだコード: `computeNumericalDerivative` (`disper26.cpp`) は呼び出し 0 件。

Flat の既定経路では界面深さ勾配に `depth_gradient_variational` を使い、AD の `Depth` で検算する。

歴史的な注記: `compute_kernels_ad_grid`（旧 `compute_dispersion_romberg_with_kernels`）
の kernel が単一レベルでしか計算されていなかったバグ (2026-07-05 `e5faa1d` で修正)
が長く見つからなかったのは、Taylor 検証 (研究アーカイブの `verify_hessian_taylor_random.py`) が
variational 側の gradient を使っていて、バグのある AD 側を通っていなかったため。
修正後は両者 ~1e-8 で一致する。

## inversion 側から見える範囲

`ForwardEngine` が公開しているスイッチ:

| 引数 | 既定 | 効果 |
|---|---|---|
| `want_kernel_u` / `want_kernel_hv` | `False` | dU/dp・dHV/dp を計算するか（上表の 84%） |
| `hessian_backend` | `"vector"` | variational Hessian の AD backend |
| `max_steps` / `tolerance` | 6 / 1e-10 | Romberg |
| `hessian_max_levels` / `hessian_tolerance` | 5 / 1e-8 | Hessian のレベル |

`compute_c` / `u_kernel_mode` / `kernel_extrapolation` / `want_value_u`・`want_value_hv`
（両方を同じ真偽値に設定。`phase_only` も有効）は**engine から渡していない**（C++ 既定のまま）。
`want_value_u`/`want_value_hv` を使わないのは、値の側の削減が 0.1% しか無いうえ
`solution.U` が NaN になり、`trace_dispersion_curve` の `_group_predict` が warm-start
ヒントにその U を使うため。

`derivatives.py` が読むのは `kernel.d_c` のみ。`d_U` / `d_HV` は `inversion/` の
どこからも読まれておらず、`Datum` も `(wave, branch, period)` だけで U・楕円率の
観測量を持たない。だから既定を off にしてある — 観測量を足すときに on にする。

`map_over_data` / `run_phase1` が公開しているスイッチ（`parallel.py`/`pipeline.py`）:

| 引数 | 既定 | 効果 |
|---|---|---|
| `ad_kernel_every` | `1`（全点を検算） | 0 で物性カーネルの AD 検算を省略し、正の N で添字 0、N、2N、… を検算する。界面深さを推定する場合は、間引いた点でも深さ勾配を求める |

`InterfaceShiftBasis` で自動選択される深さのバックエンドは Flat では `variational_ad`、球面では `spherical_ad` である。
微分を要求しない順計算では、どちらも界面勾配や Hessian 行を計算しない。

## 命名整理

**命名規則は [命名規則](naming_convention.md) に記載する。**
`m.def` 74名 + `inversion/` 公開名の全数監査と実リネームは
研究用の `naming-convention-rename` ブランチで完了した（2026-08-11）。
効いていた軸は variational か否かと AD 段数なのに
名前は `weakform` / `variational` / `full_ad` / `hybrid` / 無印が混在して対応
していなかった問題（`0d89d0f` の意味の振り替え）、Love の Hessian 4 名の整理
（`_hybrid_love` とその別名2つを削除）、`d_c`/`d_U`/`d_HV` と
`compute_c`/`want_kernel_u`/`want_kernel_hv`/`want_value_u`/`want_value_hv`
の関係の明示、GRID の 1 階 variational 単独公開（`compute_kernels_variational_grid`）
の実施記録は研究アーカイブにある。公開版の命名規則には、監査表全体を同梱していない。
この文書内の関数名は現時点の正名に更新済みで、以下の「実用経路の切り替え」節も
その表記に合わせてある。

Flat GRID の 1 階 `K_d`（界面深さ勾配 dc/dz、`compute_interface_gradient_variational_grid`）
の単独公開は B3（下記）で完了済み。

### 実用経路の切り替え（B1/B2/B3）— 完了 (2026-08-11)

精度は 2026-08-11 の修正で両経路とも 1e-08 級に並んだので、残る理由はコスト
(733 ms 対 30〜77 ms)。予定どおりの順で実施し完了した:

1. **B2**（`cfa628a`）— AD と variational を突き合わせる比較オプション
   `ad_kernel_every`。既定 1（全点、旧挙動）。安全網を先に用意。
2. **B3**（`bfe6002`）— GRID の 1 階 `K_d` 単独入口
   `compute_interface_gradient_variational_grid`（当時の名は
   `compute_interface_gradient_variational_extrapolated`）。AD の `Depth` と
   7.7e-12 で一致、double のみで 2〜6 ms。
3. **B1** — `pipeline.py` の `J[i]` を variational + K_d へ切り替え。**役割が反転**:
   本番が variational、AD は `consistency` のためだけの検算になった。

**切り替え後の Flat GRID の構成**

- 速度成分: `g_a_variational`（reduced Hessian 呼び出しの `gradient_node`、常時計算）
- 深さ成分（`depth_config` あり）: `VariationalAdDepthHessianBackend.depth_gradient_variational`
  （K_d、AD 不要）。既定バックエンドがこれを持つ。持たないバックエンド
  （`fd`、無印の `ad`）を明示選択し、かつ `ad_kernel_every`
  で AD を間引いた場合は、深さ成分の情報源が無くなるため `RuntimeError`
  ——**黙って誤った Jacobian 行を作らない**
- `consistency`: `ad_kernel_every` が AD を回した点でのみ有限値、他は NaN
- `VariationalAdDepthHessianBackend.interface_hessian_row`（Hessian 列、旧 `column`）
  は渡された `ModeSolution` から細分化レベルと各レベルの根を読む。

**検証**: 新テスト `test_phase1_weakform_jacobian.py` で `ad_kernel_every=1` と
`0` で **J がビット一致**すること、`consistency` の分位が 2.8e-11 に収まることを
確認。研究アーカイブの `verify_inv_phase1.py`（24 点、serial/pool 8 並列）で `consistency` 最大
6.33e-11（旧しきい値 1e-4 の 4 桁下）、pool と serial の J/H はビット一致。

**踏んだ落とし穴**: `depth_gradient_variational` の呼び出しを最初
`depth_backend is not None` だけで無条件ゲートしたところ、`landing.py` が
`want_hessian=False, want_kernels=False` で呼ぶ「勾配不要の純フォワード評価」
（LM のライン探索中）にまで K_d コストが付いた。`(want_kernels or want_hessian)`
を条件に足して修正 —— AD カーネルパスの既存ゲートと揃える形。

## 参照

- [命名規則](naming_convention.md) — 公開名と互換名
- [GRID variational Hessian](grid_wf_hessian.md) — 設計履歴と外挿
- [Romberg](../docs/Romberg.md) — 加速・root trace・kwarg
- [共通API](public_api.md) — パラメータ軸と微分出力
- [出力選択の回帰試験](../tests/python/test_kernel_target_switch.py)
- [root traceの回帰試験](../tests/python/test_variational_root_trace_consistency.py)
- [GRID群速度カーネルの回帰試験](../tests/python/test_u_kernel_frequency_variational_grid.py)
- [ADカーネル間引きの回帰試験](../tests/python/test_ad_kernel_thinning.py)
