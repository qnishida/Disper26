# 低水準 API による検算・詳細診断

[English edition](../docs/lowlevel_api.md)

通常の分散・感度・Hessian は、高水準 API（`disper26`）でモデルや計算済みの解を渡して求めます。
手順は[練習例](../example_jp/README.md)を参照してください。

層や周波数、根を直接指定するには `import disper26.lowlevel as ll` を使います。
必要な機能を `from disper26.lowlevel import psv, sh` や
`from disper26.lowlevel import compliance` で読み込みます。
次の関数と型は、従来の `disper26py` から呼び出すものと同じです。

| 読み込み先 | 利用できる型・関数 |
|---|---|
| `ll` | `PhysicalParameters`、`create_isotropic_parameters`、`create_fluid_parameters`、`create_vti_layer_from_depth` |
| `ll` | `search_roots`、`compute_mode_count`、`compute_group_velocity_ad`、`compute_hv_ratio` |
| `psv` | `compute_layer_matrix_p_sv`、`compute_eigenfunctions_rayleigh` |
| `sh` | `compute_layer_matrix_sh`、`compute_eigenfunctions_love` |
| `compliance` | 実験的な海底コンプライアンス計算 `compute_kernels_variational_layer_cake`（両分枝） |

従来の全機能は `import disper26py as d26_lowlevel` で利用できます。
GRID、微分、エネルギー積分、詳細診断にはこちらを使います。
新旧の低水準 API の間で物性型をそのまま渡せます。高水準の `disper26.Material` は別の型です。
層モデルの正式名は `layer_cake` です。新規コードでは `*_layer_cake` を使います。
従来の別名 `*_pancake` でも引数・既定値・計算結果は同じです。

§1–8のPythonブロックは、練習例とは独立したPythonセッションで上から順に実行できます。入力の準備も本書で完結します。

例の `alpha_v`（$V_{PV}$）と `alpha_h`（$V_{PH}$）は、それぞれ鉛直方向と水平方向に伝播するP波の速度です。
VTI固体を水平に伝播するS波では、`beta_v`（$V_{SV}=\sqrt{c_{44}/\rho}$）は鉛直偏波の速度、
`beta_h`（$V_{SH}=\sqrt{c_{66}/\rho}$）は水平偏波の速度です。
`depth`・`rho`・`eta` を含め、モデル入力の変数は層・ノードごとの配列です。これらは例の変数名であり、APIの引数名は変更しません。単位は深さ・厚さがkm、速度がkm/s、密度がg/cm³、弾性定数がGPaです。

| 操作 | 周期・周波数の指定 |
|---|---|
| Layer-cakeの根探索・単一周期の値・感度・ヘシアン | `omega` [rad/s] |
| Layer-cake / GRIDの `compute_dispersion_curve_*` | `periods` [s] |
| `compute_dispersion_romberg*`、`compute_kernels_ad_grid*`、`compute_frequency_curvature_ad_grid`、GRID界面微分 | `period` [s] |
| `compute_kernels_variational_grid`, `compute_hessian_ad_grid`, `compute_hessian_variational_ad_*_grid*` | `freq` [Hz] |

`omega = 2π / period`、`freq = 1 / period` と変換します。

## 目次

1. [入力の準備](#lowlevel-model)
2. [根探索とモードカウント](#lowlevel-roots)
3. [低水準バッチ分散曲線](#lowlevel-curves)
4. [群速度・H/V・固有関数・積分](#lowlevel-observables)
   - [海底コンプライアンス](#seabed-compliance)
5. [感度カーネル](#lowlevel-kernels)
6. [位相速度ヘシアン](#lowlevel-hessian)
7. [界面深さ感度とヘシアン](#lowlevel-interface)
8. [Earth flattening transform（EFT）と Q 補正](#lowlevel-eft-q)

<a id="lowlevel-model"></a>

## 1. 入力の準備

`create_vti_layer_from_depth` には浅い方の深さを先に渡します。
層厚は Python では深さの差の絶対値、Fortran では `bottom_depth - top_depth` です。

```python
import math
import numpy as np
import disper26.lowlevel as ll
import disper26py as d26_lowlevel

# 1. 等方性媒質: create_isotropic_parameters(vs, vp, rho)
layer_solid = ll.create_isotropic_parameters(3.2, 5.8, 2.6)
half_space = ll.create_isotropic_parameters(4.5, 8.0, 3.3)

# 2. 流体/海水層: create_fluid_parameters(vp, rho)
ocean_water = ll.create_fluid_parameters(1.5, 1.0)

# 3. VTI弾性層: create_vti_layer_from_depth(A, C, F, L, N, rho, top_depth, bottom_depth)
# 戻り値: (PhysicalParameters, thickness)
vti_layer, thick = ll.create_vti_layer_from_depth(
    20.0, 20.0, 8.0, 4.0, 4.0, 2.5, 0.0, 10.0
)

# Layer-cakeの入力一式（half_spaceは有限層に含めない）
layers = [layer_solid]
thicknesses = [15.0]

# GRIDの入力一式。低水準の形式で用意する
depth = [0.0, 10.0, 30.0, 30.0, 100.0]
rho = [2.5, 2.7, 2.9, 3.3, 3.4]
alpha_v = [5.5, 6.0, 6.5, 8.0, 8.1]
beta_v = [3.2, 3.5, 3.8, 4.5, 4.6]
is_disc = [False, False, True, False, False]  # 30 kmの浅い側をTrueにする
grid_params = [ll.create_isotropic_parameters(b, a, r)
               for b, a, r in zip(beta_v, alpha_v, rho)]
# 速度補間API用のVTI配列。この例は等方性なので VPH = VPV、VSH = VSV
alpha_h = list(alpha_v)
beta_h = list(beta_v)
eta = [1.0] * len(depth)
```

---

<a id="lowlevel-roots"></a>

## 2. 根探索とモードカウント

波種には `"Rayleigh"` または `"Love"` を、`n_search` には正の整数を指定します。
`disper26.lowlevel` の `search_roots`、`compute_mode_count`、`compute_group_velocity_ad`、
`compute_hv_ratio` は、`"Love"` と `"love"` のときだけ Love 波を計算します。
`"LOVE"` を含むその他の文字列は Rayleigh 波として扱います。
Python の `search_roots` は `n_search` がゼロ以下のとき探索区間を1つとします。
Fortran の低水準の根探索では、未定義の波種やゼロ以下の探索区間数はエラーになります。

試行位相速度での残差は
`disper26py.compute_dispersion_value(layers, thicknesses, half_space, omega, c, wave_type)`
で求めます。角周波数（rad/s）、位相速度（km/s）の順に指定してください。どちらも浮動小数点数の位置引数です。

重力を含めない通常の Rayleigh 波では、一様な海水は 1 層で指定できます。
[海底で境界条件を合わせる](../docs/fluid_layers.md#matching-a-uniform-acoustic-ocean-at-the-seabed)ため、
この場合は重み付きの符号付き残差を ppm で返します。
正規化の分母には、応力の単位に換算した固体側の水平変位を重み 0.6 で含めます。
`get_rayleigh_minors` は従来どおり海面の値を返します。残差が小さくても
速度の精度は保証されません。特に海底の鉛直変位がゼロに近いときは、
根の両側で分散関数の符号とモード数を確認してください。

```python
period_layer_cake = 5.0  # s
omega = 2.0 * math.pi / period_layer_cake

# 根探索の末尾4引数は c_min, c_max, n_search, wave_type (位置引数)
roots_rayleigh = ll.search_roots(
    layers, thicknesses, half_space, omega, 2.0, 4.4, 200, "Rayleigh"
)
roots_love = ll.search_roots(
    layers, thicknesses, half_space, omega, 3.2, 4.4, 200, "Love"
)
if not roots_rayleigh or not roots_love:
    raise RuntimeError("根が見つかりません。モデル・探索範囲を確認してください。")
c_rayleigh = roots_rayleigh[0]
c_love = roots_love[0]

# 根の両側のカウントからモードブランチ（mode branch）を確認（この例では基本モード）
delta_rel = 3e-4  # 根の両側を調べる相対窓幅
for wave, cp in (("Rayleigh", c_rayleigh), ("Love", c_love)):
    counts = [ll.compute_mode_count(
        layers, thicknesses, half_space, omega, cp * (1.0 + sign * delta_rel), wave
    ) for sign in (-1, 1)]
    assert counts == [0, 1], (wave, counts)

# 旧実装の連続カウントは診断用。整数部をモード番号として使わない
cont_mode = d26_lowlevel.compute_continuous_mode_count(
    layers, thicknesses, half_space, omega, c_rayleigh, "Rayleigh"
)
```

根そのものの整数カウントは丸めに左右されます。近接した根では上の固定窓に複数の根が入ることがあるため、窓幅の調整とモードブランチの確認が必要です。`search_roots` の符号変化スキャンには取り逃しの可能性もあります。モードブランチを指定したGRID計算には§5の `branch` または [高度な利用](../example_jp/README.md#advanced) の `ForwardEngine` を使い、診断は [モードカウント](../docs/mode_counting.md) を参照してください。

---

<a id="lowlevel-curves"></a>

## 3. 低水準バッチ分散曲線の計算

この節は `disper26py` の既存バッチです。通常の計算は [練習例](../example_jp/README.md) の共通APIを使います。
両者は数値カーネルを共有しますが、探索・予測の制御は同一ではありません。
低水準バッチには共通APIの `predictor` / `verify_mode` を渡せません。

複数周期の位相速度はC++バッチAPIで計算できます。周期列は正・有限で、重複のない昇順または降順にします。GILを解放するため独立したモデル等をPythonスレッドで並列化できますが、一つの曲線内の追跡は逐次処理です。

```python
periods = [2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0]  # 単調な周期列

# Layer-cake モデルの一括計算
layer_cake_curve = d26_lowlevel.compute_dispersion_curve_layer_cake(
    layers, thicknesses, half_space,
    periods=periods, wave_type="Rayleigh", branch=0,
    c_min=2.0, c_max=4.4, verify_branch=True
)
c_layer_cake = layer_cake_curve["phase_velocities"]

# GRID モデル (速度基底): §1で構築した入力を使う
grid_curve = d26_lowlevel.compute_dispersion_curve_romberg_grid_velocity_vti(
    depth, rho, alpha_h, alpha_v, beta_h, beta_v, eta,
    is_disc, periods, wave_type="Rayleigh", c_guess=3.5, branch=0
)
c_grid_velocity = grid_curve["phase_velocities"]
print("GRID fallback回数:", grid_curve["fallback_count"])
```

海水に重力を入れていない Layer-cake では、初回と再探索で `branch=0` を指定すると、
`(c_min, c_max)` 内で検出した根のうち位相速度が最も低いものを選びます。
`verify_branch=True` でも、このときの番号は区間内の順序です。全体のモード番号と照合するのは予測した根だけです。
GRID の `branch=0` は各レベルで位相速度順の先頭の根を指定します。既定の `branch=None` は近い根を追跡する経路で、モードブランチを指定した場合とは処理時間も異なります。

一様な海水層で流体 Cowling 重力が有効な場合、`verify_branch=True` は初回と再探索でも
全体の位相速度順で番号を確認します。指定した根が `(c_min, c_max)` の外にあれば
例外になります。[コンプライアンスの例](#seabed-compliance)のモデルでは、外部重力波の位相速度は
周期 100 秒で約 0.13717 km/s です。周期 20 秒では約 0.03122 km/s まで下がり、
既定の下限 `c_min=0.1` を下回ります。両方の周期を計算するには `c_min=0.01` と指定してください。
番号を確認しないスキャンでは従来どおり指定区間内の根を数えます。

戻り値には `relative_errors`、`converged_levels`、`fallback_mask` もあります。fallbackは予測から通常探索へ戻ったことを示し、それ自体は失敗ではありません。Layer-cakeのレベルは `-1`、相対誤差は `NaN` です。バッチと単点計算の整合性・fallbackの回帰確認は [test_phase_velocity_curves.py](../tests/python/test_phase_velocity_curves.py) を参照してください。

---

<a id="lowlevel-observables"></a>

## 4. 群速度・H/V比・固有関数・エネルギー積分

`compute_layer_matrix_p_sv` と `compute_layer_matrix_sh` は、背景重力を含まない
弾性固体の単層伝播行列（通常の Haskell 行列）を返します。
背景重力を含めて Rayleigh 波の分散を直接計算するには、高水準 API の
[`compute_dispersion_cowling_rayleigh`](public_api.md#cowling-近似による-rayleigh-波の直接計算) を使います。

位相速度には正の値を指定します。せん断剛性がゼロの流体を渡すと、行列の要素が
非有限値になることがあります。第2引数 `dz` は上向きを正とする符号付き距離（km）です。
層厚が `h` のとき、下面から上面へ伝播させるには `h`、上面から下面へは `-h` を指定します。
状態ベクトルの順序は P-SV が `[uz, szz, ur, szr]`、SH が `[uy, tyz]` です。
[固有関数](../docs/eigen_function.md)の出力中の深さは下向きを正とします。

```python
# 1. 群速度 U (Full AD による厳密微分)
U = ll.compute_group_velocity_ad(
    layers, thicknesses, half_space, omega, c_rayleigh, "Rayleigh"
)

# 2. H/V比 (符号付き楕円率 y3/y1)
# ※流体層が存在する場合は、自動的に海底面 (固体表面) で評価されます
hv = ll.compute_hv_ratio(
    layers, thicknesses, half_space, omega, c_rayleigh, "Rayleigh"
)

from disper26.lowlevel import psv, sh

# 3. 固体層の下面から上面への伝播
matrix_psv = psv.compute_layer_matrix_p_sv(layers[0], thicknesses[0], omega, c_rayleigh)
matrix_sh = sh.compute_layer_matrix_sh(layers[0], thicknesses[0], omega, c_love)

# 固有関数の分割数は位置引数で渡す
ef_love = sh.compute_eigenfunctions_love(layers, thicknesses, half_space, omega, c_love, 50)
ef_rayleigh = psv.compute_eigenfunctions_rayleigh(
    layers, thicknesses, half_space, omega, c_rayleigh, 50
)

# 4. 解析的エネルギー積分 (固体モデル)
I1, I2, I3, c_energy = d26_lowlevel.compute_energy_integrals_analytical_rayleigh(
    ef_rayleigh, layers, thicknesses, half_space, omega, c_rayleigh
)
```

[Rayleigh 波の解析積分](../docs/energy_integral.md#rayleigh-wave-in-a-solid)では、
厚い固体層の内部でも各点の状態から積分を再開します。すべての点に同じ解を
同じ規格化で与えてください。層内の値をゼロや補間値で仮に埋めると、積分結果が
変わる場合があります。各層の上端の状態だけから積分する場合は、地表と
半無限層の上端を含む界面の点だけを渡してください。

固有モードを求めた場合は、層内の点を含む配列をそのまま渡してください。
固有関数の出力は固体層ごとに最大64区間です。分割幅が水平波長の半分
$\pi c/\omega$ より大きいと、丸め誤差の増幅で積分の精度が落ちることがあります。
高水準の `disper26.compute_energy_integrals` は必要に応じて内部の分割をさらに
細かくし、表面に流体層があるモデルにも対応します。

---

### 符号付きRayleigh楕円率

`hv_ratio` は符号付きの比 ε = y3/y1 で、`d_HV` と `hv_ratio` の勾配はその微分です。
従来の振幅比から意味が変わりました。C・Fortranと旧名を含め、同じ規約を使います。
zを上向き、波の位相を exp(i(kx−ωt)) とすると、固有関数配列 `uz` と `ur` は
それぞれ y1 と y3 を格納し、水平変位の複素振幅は i·y3 です。
波が正の x 方向に伝播するとき、ε > 0 は媒質粒子の楕円運動が prograde、ε < 0 は retrograde であることを示します。
粒子が楕円の最上点を通る瞬間の水平速度は、prograde では波の進行方向、retrograde ではその反対を向きます。

Layer-cakeとGRIDでは、固体自由表面、または海底の固体側で評価します。
せん断応力ゼロの条件から、$Y_{14}\ne 0$ のとき、固体側の小行列式を用いて $\epsilon=-Y_{12}/Y_{14}$ と表せます。
従来の海底振幅には自由表面の法線応力条件が使われていました。
GRIDでは値と勾配を符号付きで外挿します。一定物性の区間を一様に摂動した場合の層感度は、
その区間の両端ノードの感度を足して比較できます。

振幅比 E = |ε| の微分は、ε ≠ 0 では sign(ε)·dε/dp です。
水平変位がゼロを横切るときは |ε + 勾配 · Δp| から振幅を予測できます。
滑らかなゼロ交差では符号付き比を微分できますが、振幅の微分と正規化感度
(p/ε)·dε/dp は特異になります。鉛直変位がゼロの点は比の極で、値と感度は未定義です。低水準 API ではこの極で比と感度が NaN になります。Love 波と未要求の出力には既存の可用性規則が適用されます。

極の近くでは H/V が有限でも、`compute_kernels_fd_layer_cake` の固定の相対摂動幅（0.0001）の範囲で値が大きく変わることがあります。
局所的な感度には自動微分を使ってください。差分で検算するときは摂動幅を変え、両側で同じモードを追えているか確認してください。

<a id="seabed-compliance"></a>

### 海底コンプライアンス

実験的機能 `disper26.lowlevel.compliance` で
`disper26py.compliance.compute_kernels_variational_layer_cake` を再公開しています。
従来の `disper26py.compute_compliance_kernels_variational_layer_cake` も同じ引数、
既定値、戻り値で引き続き使えます。どちらの分枝でも固体側の重力はゼロです。

固定した圧縮性海水 1 層と平坦な等方多層固体を使います。鉛直変位は上向き正、
海底とともに動く圧力計のラグランジュ圧力を $p_b=-T_{zz}$ とします。
符号付き D/P は $R=u_z/p_b$（km/GPa）、規格化コンプライアンスは $-kR$（1/GPa）です。
m/Pa、1/Pa に換算するにはそれぞれ $10^{-6}$、$10^{-9}$ を掛けます。

```python
import math
import disper26.lowlevel as ll
from disper26.lowlevel import compliance

sea = ll.create_fluid_parameters(1.5, 1.03, gravity=0.00980665)
crust = ll.create_isotropic_parameters(3.2, 5.8, 2.7)
mantle = ll.create_isotropic_parameters(4.5, 8.0, 3.3)
external = compliance.compute_kernels_variational_layer_cake(
    [sea, crust], [3., 20.], mantle, 2*math.pi/100,
    branch="external_gravity", depths=[0., 10., 20., 30.])
print(external["dp_ratio"], external["diagnostics"]["mode"])
print(external["layer_kernels"]["dp_ratio"])

water0 = ll.create_fluid_parameters(1.5, 1.03)
args0 = ([water0, crust], [3., 20.], mantle, 2*math.pi/10)
speed = ll.search_roots(*args0, 2.5, 3., 500, "Rayleigh")[0]
rayleigh = compliance.compute_kernels_variational_layer_cake(
    *args0, branch="rayleigh", phase_velocity=speed, depths=[0., 10., 20., 30.])
print(rayleigh["dp_ratio"])
```

上の例で $R$ は外部重力波が $-0.05683359$、Rayleigh 波が $-0.48599413$ です。
`external_gravity` では流体の内部重力を正値（km/s²）に設定し、
通常の自由表面条件（`gravity_surface_scale=0`）のまま、
圧縮性を含む剛体海底の根から連成根まで追跡します。
海水層を除いた固体のモード数と海底応力の符号を使い、固体応答の極を越えないようにします。
荷重を増やす各ステップの途中でも荷重とその傾きを調べます。分枝が折り返すなど、
所定の荷重まで同じ根を追跡できない場合は例外になります。
`rayleigh` では無重力のモデルと同じ角周波数で計算した位相速度を渡します。
固体側の極に近い誤入力を検出するため、位相速度の相対 Newton 補正と、
単位圧力あたりの流体側・固体側の変位の差を確認します。
変位がゼロでも符号付き微分を返します。圧力節や分枝を識別できないときは例外になります。

両分枝とも固体の背景重力はゼロとします。非常に軟らかい堆積層が厚いと、
この近似の影響が大きくなり得ます。別途計算する[一次重力補正](public_api.md#重力補正)は
無重力の Rayleigh 解の位相速度と群速度が対象です。外部重力波や D/P のカーネルには適用できません。

- `phase_velocity`、`wavenumber`、`dp_ratio`、`normalized_compliance` は
  $c$、$k=\omega/c$、$R$、$-kR$ です。
- `point_kernels` と `layer_kernels` は `phase_velocity`、`dp_ratio`、
  `normalized_compliance` の絶対微分です。各配列の列順は Vs、Vp、Rho です。
  層積分は固体の最上層から半無限層までを並べます。深さごとの値にはさらに 1/km が付きます。
- `depths` に海底からの深さ（km）を昇順、重複なしで指定します。
  出力の `depth` と `layer_index` には指定した固体界面の上側・下側が含まれます。
  `layer_index` は海水層を 0 として数えます。有限の固体層 `i` の層積分は、
  `layer_kernels` の各配列の `i - 1` 行目（0 始まり）にあります。
  半無限層の番号は `-1` で、層積分は最終行です。深さを省略すると点の配列は空になります。
- `diagnostics` には分枝、符号付きのモード番号、残差、根の探索での評価回数、
  `solid_slope`（周波数を固定した $-\partial R_s/\partial c$）、分母の条件数が入ります。
  残差は外部重力波では規格化した応力の不一致、Rayleigh 波では位相速度に対する
  Newton 補正の相対値です。
- 外部重力波の `diagnostics["log_t"]` は $x=\log[(g/(\omega c))^2-1]$ です。
  深さ別と層積分の両方で `log_t` の微分を返します。丸めにより $c=g/\omega$ となり
  位相速度の微分がアンダーフローしても、$x$ や D/P の感度が残ることがあります。
  $x$ には返された値をそのまま使ってください。

堆積層のモードと接近すると外部重力波の番号が変わることがあります。
群速度が負の根を挟むと、異なる根に同じ符号付きカウントが付くことがあります。
この場合は分枝名と返された位相速度も使って根を識別してください。
[モード計数](../docs/mode_counting.md#uniform-cowling-ocean)と
[変分式](sensitivity_implementation_map.md#compliance)を参照してください。
[堆積層を含む実行例](../examples/seabed_compliance.py)では、外部重力波と Rayleigh 波について、深さごとの感度と各層での積分値を表示します。

<a id="lowlevel-kernels"></a>

## 5. 感度カーネル (1階微分: dc/dp, dU/dp, d(H/V)/dp)

VTI の GRID では `compute_kernels_variational_grid` と変分 Hessian のノード内軸順は
`(Rho,A,C,F,L,N)` です。`compute_kernels_ad_grid` と界面 Hessian 行の物性部分は
`(A,C,F,L,N,Rho)` です。界面行と変分 Hessian を組み合わせる際は、各ノードの
6成分を同じ順に並べてください。末尾の界面深さ成分はそのまま使います。

### Layer-cake モデル

位相速度・群速度・H/Vの感度をFull ADで計算します。LoveのH/Vは定義されず、対応する値・感度は `NaN` になります。

```python
kernels = d26_lowlevel.compute_kernels_ad_layer_cake(
    layers, thicknesses, half_space, omega, c_rayleigh,
    wave_type="Rayleigh",
    sensitivity_mode="Isotropic",  # または "VTI"
    compute_thickness=False        # 層厚さ感度も求める場合は True
)

for k in kernels:
    print(f"Layer {k.layer_index} [{k.parameter_name}]: dc/dp={k.d_c:.6e}, dU/dp={k.d_U:.6e}, d(HV)/dp={k.d_HV:.6e}")
```

`layer_index` は有限層の0始まりの番号で、半無限媒質は `-1` です。このLayer-cake APIの物性成分の順序は `Isotropic` が `(Vs,Vp,Rho)`、`VTI` が `(Rho,A,C,F,L,N)` です。感度の単位は出力量の単位を入力パラメータの単位で割ったものです。

### GRID モデル (Romberg 加速)

ここから§7までは**弾性定数補間 GRID**を使います。§3の速度補間の曲線とは区別し、このモデルの10秒・Rayleigh基本モードの根を求め直します。レベル別の根を共有して、感度とヘシアンを同じモードブランチで評価します。

```python
period_grid = 10.0
derivative_level = 5
trace = d26_lowlevel.compute_dispersion_romberg_levels(
    depth, grid_params, is_disc, period=period_grid,
    wave_type="Rayleigh", c_guess=3.5, branch=0,
    max_steps=derivative_level, minimum_trace_level=derivative_level,
)
grid_roots = trace["phase_velocity_roots"]
accepted_level = trace["phase_accepted_level"]

c_grid, U_grid, hv_grid, level, rel_err, kernels_grid = d26_lowlevel.compute_kernels_ad_grid(
    depth, grid_params, is_disc,
    period=period_grid, wave_type="Rayleigh", c_guess=trace["phase_velocity"],
    sensitivity_mode="Isotropic", max_steps=derivative_level,
    phase_velocity_roots=grid_roots, phase_accepted_level=accepted_level,
)
print("GRID c, level, rel_err:", c_grid, level, rel_err)
```

GRIDの `layer_index` はノード番号です。物性感度のほか、不連続面深さの `Depth` 成分が含まれます。`dU/dp` の既定経路は `variational_frequency_ad` です。要求しなかった感度成分はゼロなので、ゼロを必ずしも物理的な無感度と解釈しないでください。
界面深さ感度を有限差分で確認する際は、同じ深さにある上下のノードを一緒に動かします。[Love波の群速度の回帰テスト](../tests/python/test_u_kernel_frequency_variational_grid.py)に例があります。

`max_steps` / `max_levels` は細分化の上限です。§7の界面微分では `max_level` と指定します。返された `rel_err` とレベルを確認し、要求精度を満たすか判断してください。この5レベル例は実行方法を示すもので、すべての量が指定許容値まで収束したという保証ではありません。

---

<a id="lowlevel-hessian"></a>

## 6. 位相速度ヘシアン (2階微分: d²c/dp²)

Layer-cake の Hessian の軸は物性のみです。互換引数 `compute_thickness` を
指定しても層厚の行・列は追加されません。一次の層厚感度には感度カーネルの
`compute_thickness=True` を使います。

主要経路は**変分法 + 1階AD**です。速度と精度はモデル・積分法・バックエンドに依存します。比較条件は[実装マップ](sensitivity_implementation_map.md) を参照してください。Full ADの `compute_hessian_ad_layer_cake` は独立した検算に利用できます。

### 1. Layer-cake モデルのヘシアン

```python
# Rayleigh波
res_rayleigh = d26_lowlevel.compute_hessian_variational_ad_rayleigh_layer_cake(
    layers, thicknesses, half_space, omega, c_rayleigh,
    sensitivity_mode="Isotropic",
    use_analytical=True  # 閉形式の積分。固体上の連続した表面流体層にも対応
)
H = res_rayleigh["hessian"]   # 2次元 numpy array
g = res_rayleigh["gradient"]  # 1次元 numpy array

# Love波
res_love = d26_lowlevel.compute_hessian_variational_ad_love_layer_cake(
    layers, thicknesses, half_space, omega, c_love,
    sensitivity_mode="Isotropic", use_analytical=True,
)
```

### 2. GRID モデルのヘシアン (ノードパラメータ感度)

```python
res_grid = d26_lowlevel.compute_hessian_variational_ad_rayleigh_grid(
    depth, grid_params, is_disc,
    freq=1.0 / period_grid, c_guess=c_grid,
    sensitivity_mode="Isotropic", max_levels=derivative_level,
    phase_velocity_roots=grid_roots, phase_accepted_level=accepted_level,
)
H_grid = res_grid["hessian"]
parameter_labels = list(zip(res_grid["layer_indices"], res_grid["parameter_names"]))
print("GRID Hessian:", H_grid.shape, parameter_labels)
```

この5ノード・等方性例の物性ヘシアンは15×15です。界面深さは含まれず、§7で別に扱います。配列の対応には必ず `parameter_names` と `layer_indices` を使ってください。API間で同じ列順とは限りません。

固体媒質上に流体層が連続している場合、Rayleigh波のLayer-cake弱形式では解析積分も使えます。低水準の既定値 `use_analytical=False` は台形積分です。GRIDヘシアンでは流体を波動場に含めますが、**流体ノードは既知・固定**とし、対応する勾配・ヘシアン行列要素はゼロです。海底は重複深さの不連続面として指定します。

---

<a id="lowlevel-interface"></a>

## 7. 界面深さ感度とヘシアン

Layer-cakeの $K_d$ は各境界のカーネルです。幾何パラメータ $q$ に対する感度は $dc/dq=\sum_b [K_d]_b\,dz_b/dq$ で、層厚変更と一つの界面だけの移動では動く境界が異なります。以下の GRID の例は Flat の深さと変分法の境界カーネルを使います。

```python
# Layer-cake 界面感度 Kd
kd_rayleigh = d26_lowlevel.compute_interface_kernels_variational_rayleigh_layer_cake(
    layers, thicknesses, half_space, omega, c_rayleigh
)

# 30 kmの不連続面: 不連続面番号は0、浅い側のノード番号は2
discontinuity_index = 0
grad_z = d26_lowlevel.compute_interface_gradient_variational_grid(
    depth, grid_params, is_disc,
    period=period_grid, wave_type="Rayleigh", c_root=c_grid,
    discontinuity_index=discontinuity_index, max_level=derivative_level,
    phase_velocity_roots=grid_roots, phase_accepted_level=accepted_level,
)
row_z = d26_lowlevel.compute_interface_hessian_row_variational_ad_grid_extrapolated(
    depth, grid_params, is_disc,
    period=period_grid, wave_type="Rayleigh", c_root=c_grid,
    discontinuity_index=discontinuity_index, max_level=derivative_level,
    sensitivity_mode="Isotropic",
    phase_velocity_roots=grid_roots, phase_accepted_level=accepted_level,
)
```

この例の `row_z` は、各ノードの `(Vs,Vp,Rho)` 順の15成分と、不連続面深さの1成分からなる16要素です。最後は $d^2c/dz^2$ です。物性ヘシアンとは出力形状が異なります。

---

<a id="lowlevel-eft-q"></a>

## 8. Earth flattening transform（EFT）と Mineos の Q 補正

ここでは §1〜7 と同じ数値を球面モデルの入力として使います。元の平面モデルやその根は上書きしません。
有限層の例では論文の Rayleigh 波の設定を、GRID の例では Computer Programs in Seismology（CPS）の Love 波の設定を使います。

```python
r_earth = 6371.0

# 1. 論文の Rayleigh 波の設定で有限層を平坦化
flat_layers, flat_thick = d26_lowlevel.earth_flattening_transformation_layers(
    layers, thicknesses, planet_radius=r_earth, wave_type="Rayleigh"
)

# 2. CPS の Love 波の設定で GRID ノードを平坦化
flat_depths, flat_params, flat_disc = d26_lowlevel.earth_flattening_transformation_grid(
    depth, grid_params, is_disc, planet_radius=r_earth, wave_type="Love",
    grid_policy="spherical_cps"
)

# 3. 元の参照周期モデルを、対象周期20秒に補正
corrected_layers = d26_lowlevel.apply_mineos_physical_dispersion_model(
    layers, qkappas=[57823.0], qmus=[600.0], tref_s=1.0, period_s=20.0
)
```

両方の変換関数で、既存の `flattening_exponent` の後に `wave_type` と `grid_policy` を指定できます。
明示的な EFT の既定は `spherical_ba97` です。次の表の設定では、$x=r/R$ とすると固体の弾性定数の倍率は $x^p$、
密度の倍率は $x^q$ であり、`flattening_exponent` を $e$ として $p=-e$、$q=2-e$ となります。

| `grid_policy` | Rayleigh 波 $(p,q,e)$ | Love 波 $(p,q,e)$ |
|---|---|---|
| `spherical_ba97` | 0, 2, 0 | 3, 5, −3 |
| `spherical_cps` | 0.275, 2.275, −0.275 | 3, 5, −3 |
| `spherical_ba97_legacy` | 2, 4, −2 | 2, 4, −2 |

明示した指数を優先します。波種依存の変換で `wave_type` も固定指数も指定しない場合、
`debug_refined_grid_layers` を含めエラーになります。順計算・微分は計算対象の波種を使います。
上記 3 設定では流体の密度を保存し、$C$ を $x^{-2}$ 倍します。
`spherical_experimental_density` では引数が直接 $q$（既定 $-2.275$）です。
専用の `*_experimental_density` 変換関数は従来の `density_exponent=2.275` を維持します。

生の配列には履歴が残らないので、平坦化後は波種ごとに管理し、二重変換を避けてください。
低水準 API の根は平面系です。速度と微分に CPS の追加補正を適用する場合は
[共通 API](public_api.md#eft-policies) を使います。

Layer-cakeの平坦化関数は渡した有限層だけを変換し、`half_space` を自動変換しません。上の出力だけでは半無限媒質まで平坦化した一式にはなりません。GRID関数は最深ノードも変換します。

上の GRID 変換で得たノードは `grid_policy="flat"` で使います。球面深さで補間する場合は、元の球面ノードを渡し、順計算と微分の両方に同じ球面の `grid_policy`、半径、指数を指定します。使い分けは[弾性定数補間 GRID の深さ座標](public_api.md#grid-depth-coordinates)を参照してください。

`compute_kernels_ad_grid` は既定で界面ごとに `Depth` 成分を返します。重力を無視した全層固体の球面 GRID で弾性定数を補間する場合は、要求した位相速度・群速度・Rayleigh 波の H/V の球面深さ微分が入ります。物性成分だけを求めるには `include_interface_depths=False` を指定します。固定レベルの `compute_interface_hessian_row_ad_grid` には順計算と同じ `grid_policy`、`planet_radius`、`flattening_exponent` を渡し、そのレベルの位相速度の深さ微分を `dc_dz` に指定します。

Q補正も渡したリストのみが対象です。半無限媒質には `apply_mineos_physical_dispersion` を別途適用します。Qのリスト長は物性リストに合わせ、各対象周期の補正は元の参照周期モデルから行います。この補正では $Q_\kappa$ と $Q_\mu$ を使い、非弾性による分散を対象周期での実数の弾性定数に反映します。補正後の分散を求めるには、その周期で実数の分散方程式を解き直します。

---
