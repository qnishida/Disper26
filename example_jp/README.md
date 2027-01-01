# Disper26 の練習例

[English edition](../examples/README.md)

例 1〜3 では高水準 API（`import disper26 as d26`）を使い、モデルの作成から分散曲線・固有関数・感度・Hessian の計算までを試します。
例 4 では低水準 API を使って海底コンプライアンスを求めます。
例 5〜6 では高水準 API で重力の影響を調べます。
例 7 では海底での残差が許容値を超えたときに、どの計算結果を利用できるか確認します。
論文で扱う手法から日常の利用に役立つものを選んだ例で、全図の再現は目的にしていません。
入力は各スクリプト内にあり、別の研究用リポジトリや論文ソースは不要です。

## 実行の準備

[インストール手順](../docs/install.md)に従い、専用のPython環境とビルドに必要なライブラリを準備します。
その環境でリポジトリのルートから次のコマンドを実行し、Disper26と練習例のテストに使うpytestなどをインストールします。

```sh
python -m pip install '.[test]'
```

開発中はソースの変更後に拡張モジュールを再ビルドします。
開発時のビルド・回帰確認手順は [READMEの検証手順](../README.md#verification) に記載しています。

## 1. モデル作成と分散曲線

```sh
python -m examples.basic_dispersion
```

[basic_dispersion.py](../examples/basic_dispersion.py) は、Rayleigh波とLove波の基本モード（`mode=0`）の位相速度を、
周期2〜20秒、0.5秒刻みで計算します。厚さ10 kmの層とその下の等方半無限媒質を用い、上層が等方の場合と
VTI（鉛直軸を対称軸とする横等方性）の場合を比較します。等方層の $V_S$ は3.00 km/sで、VTI層では
$V_{SH}$ だけを3.15 km/sに上げます。両モデルとも上層の $V_{SV} = 3.00$ km/s、
$V_{PH} = V_{PV} = 5.20$ km/s、$\eta = 1$、密度は2.5 g/cm³です。

![Rayleigh波の曲線は両モデルで重なる。Love波の位相速度はVTIモデルの方が高く、長周期側で差が縮まる。](../docs/figures/examples/dispersion.png)

$V_{SH}$ だけを変えるとLove波の位相速度が変化し、Rayleigh波の曲線は重なります。
周期5秒でLove波の位相速度は3.184 km/sから3.339 km/sに上がり、周期20秒では差が0.040 km/sに縮まります。
図中のシンボルは1秒間隔です。

`python -m examples.tracking_options` で[追跡の例](../examples/tracking_options.py)を実行できます。
開始周期、初期速度範囲、両端でのモード番号の確認を指定し、違反時には `on_violation="fallback"` で再探索します。
既定では最長周期から計算し、入力順に結果を返します。

`verify="endpoints"` で中間の周期に表示される `mode verified: False` は、
モード番号が未確認という意味です。計算自体は成功している場合があります。
両端で番号が一致しても、途中でモードが変わる可能性が残ります。
全周期で番号を確認するには `verify="every"` を指定します。[共通公開 API](../docs_jp/public_api.md) も参照してください。

### 周期8秒のRayleigh波の固有関数

等方モデルの周期8秒の点で、Rayleigh波の変位が半無限媒質内で減衰する様子を調べます。
深さ30 kmまで変位を出力するため、深さ10〜30 kmの区間と30 km以深の半無限媒質に同じ物性を指定します。
物性境界は深さ10 kmの一か所です。

```python
import disper26 as d26

model = d26.create_model([0., 10., 30.], kind="layer_cake", vs=[3., 4.5, 4.5],
                         vp=[5.2, 8., 8.], rho=[2.5, 3.3, 3.3])
solution = d26.compute_dispersion(model, period=8., wave="Rayleigh", mode=0)
profile = d26.compute_eigenfunctions(solution, num_sub_layers=40)
ur, uz = profile.components["ur"], profile.components["uz"]
```

![周期8秒の水平変位は深さ約3.8 kmで符号が変わり、鉛直変位は深さ30 kmで地表の2.7%に減衰する。](../docs/figures/examples/rayleigh_eigenfunctions.png)

両成分を地表の鉛直変位 `uz[0]` で規格化し、符号と振幅比を保って表示しています。
水平成分 `ur` は深さ約3.8 kmで符号が変わります。鉛直成分 `uz` は深さ10 kmの境界（点線）で地表の約36%、
深さ30 kmで約2.7%まで減衰します。
水平変位の位相因子 $i$ は `ur` の値には含まれません。[固有関数の符号・位相の規約](../docs/eigen_function.md)

2枚のPNGを再生成するには、練習例に使った環境にMatplotlibを追加し、リポジトリのルートから[作図スクリプト](../examples/plot_layered_model.py)を実行します。

```sh
python -m pip install matplotlib
python -m examples.plot_layered_model docs/figures/examples
```

### 同じ球面 Layer-cake モデルで Love 波・Rayleigh 波の位相速度を求める

この例では、Earth flattening transform（EFT）をソルバーに任せる場合と、
計算前に明示的に適用する場合を比較します。どちらも球面モデルの各層を平面モデルの 1 層に変換するため、
各波の位相速度（km/s）は 2 通りの計算で一致します。固体の密度を変換する際の指数も表示します。

球面モデルの物性や界面深さに対する微分が必要な場合は、元の球面モデルを渡してください。
[EFT の設定](../docs_jp/public_api.md#eft-policies)と
[Computer Programs in Seismology（CPS）の速度補正](../docs_jp/public_api.md#cps-の追加速度補正)も参照してください。

```python
import disper26 as d26

earth = d26.create_model(
    [0., 20., 70.], kind="layer_cake", geometry=d26.Geometry("spherical_ba97"),
    vs=[3.2, 3.7, 4.6], vp=[5.8, 6.5, 8.1], rho=[2.6, 2.9, 3.4],
)
for wave in ("Rayleigh", "Love"):
    direct = d26.compute_dispersion(earth, wave=wave, period=100.)
    flat = d26.earth_flattening_transformation(earth, wave=wave)
    explicit = d26.compute_dispersion(flat, wave=wave, period=100.)
    print(wave, direct.eft.q, direct.phase_velocity, explicit.phase_velocity)
```

## 2. 勾配モデルと収束診断

```sh
python -m examples.gradient_convergence
```

[gradient_convergence.py](../examples/gradient_convergence.py) は `kind="grid"`、`interpolation="stiffness"` で
弾性定数補間 GRID を作ります。深度ノード間で弾性定数と密度を線形補間し、
Romberg の最大レベル `Options.max_steps` を変えて計算結果を表示します。
例えば `max_steps=5` ならレベル 0 から 5 までの最大 6 段階を使えます。

位相速度に加え、採用レベル、推定相対誤差、収束状態を確認します。
小さいレベル上限での未収束は意図したものです。表に状態を表示するため、この例では
重複する `ConvergenceWarning` の表示を抑えています。
推定相対誤差は外挿した位相速度の変化から求めます。実際の誤差を測るには独立した参照解が必要です。

## 3. 感度カーネルとHessian

```sh
python -m examples.kernels_hessian
```

[kernels_hessian.py](../examples/kernels_hessian.py) は、`basis="velocity_iso"` の位相速度勾配と
Hessianを計算します。返されたパラメータ軸から上側の層のVsを選び、Vpと密度を
固定してVsだけを変えた場合の一次・二次Taylor近似を作ります。
物性を変えて順計算し直した値と比較することで、微分結果の使い方を確認できます。

二次近似が改善するのはこの例の小さな摂動で確認する性質です。大きな変更や異なる
モードへの移動まで保証するものではありません。Hessianの独立した誤差推定がない
場合は、診断を `not_evaluated` として表示します。

## 4. 海底コンプライアンス

```sh
python -m examples.seabed_compliance
```

[seabed_compliance.py](../examples/seabed_compliance.py) は水深 3 km の海の下に、
厚さ 0.8 km の堆積層、12 km の地殻、半無限のマントルを置きます。
周期 100 秒の海洋外部重力波では海水のみに重力を入れて分枝を追跡します。
周期 10 秒の Rayleigh 波では無重力の海水・固体連成系の根を求めます。
両方に実験的な [disper26.lowlevel.compliance](../docs_jp/lowlevel_api.md#seabed-compliance) を使います。

表示するのは符号付き D/P と、Vp、密度を固定したときの Vs に対する感度です。
海底下 0.8 km と 12.8 km には、界面の上下のカーネルを 1 行ずつ表示します。
`layer_index` では堆積層が 1、地殻が 2、半無限のマントルが `-1` です。
`layer_kernels` は海水層を除くため、対応する行番号は順に 0、1、2 です。
このモデルと周期で堆積層全体の Vs を一様に変えた場合、
D/P の微分は外部重力波で +0.100976 s/GPa、Rayleigh 波で −0.004056 s/GPa です。

<a id="gravity-examples"></a>

## 5. 重力による位相速度の一次補正

```sh
python -m examples.gravity_phase_correction
```

[gravity_phase_correction.py](../examples/gravity_phase_correction.py) では、
水深 3 km の海水層、厚さ 20 km の地殻、その下の半無限のマントルからなるモデルを使います。
基準は重力を入れずに求めた周期 100 秒の Rayleigh 波の基本モードです。

- **全領域に同じ重力加速度を与える場合**は `region="all"` を指定します。既定の `"solid"` では海水の寄与が抜けます。
  基準の位相速度 `phase_velocity` に `delta_c` を一度だけ加えます。
- **層ごとに重力加速度が異なる場合**は、`layer_coefficients` の各係数（秒）にその層の重力加速度（km/s²）を掛けて合計します。
  係数の配列は海水を含む全有限層に対応します。半無限層の寄与は `halfspace_coefficient` に半無限層の重力加速度を掛けて別に加えます。

## 6. Cowling 近似で分散を直接計算する

```sh
python -m examples.cowling_rayleigh
```

[cowling_rayleigh.py](../examples/cowling_rayleigh.py) では、重力を含む分散方程式から
位相速度と符号付き群速度を求めます。海域の結果を例 5 と比較しましょう。
周期は 100 秒、重力加速度は全領域で 0.00980665 km/s²（`region="all"`）です。

| 計算方法 | 位相速度（km/s） |
|---|---:|
| 重力なしの基準解 | 4.050581 |
| 一次補正による予測 | 4.047010 |
| Cowling 近似の直接解 | 4.045996 |

この例では重力による変化量が一次補正で −0.003571 km/s、直接解で −0.004585 km/s です。
両者の差は直接解の変化量の大きさの約 22% です。この差から数値誤差は推定できません。
各層の寄与を調べるには一次補正の係数を使います。指定した重力加速度での位相速度と群速度を
求めるには直接計算を使います。

直接解にはすでに重力の効果が含まれます。モード番号を確認できるのは重力なしの基準解だけです。
`diagnostics.status` が `"missing"` なら、基準の位相速度と直接解の位相速度・群速度は
すべて NaN で使えません。原因は `diagnostics.missing_reason` で確認します。
計算結果が欠損していても、波が物理的に存在しないとは判断できません。

海水層を除いた陸域でも計算します。陸域で `region="fluid"` を指定すると、
計算に使う重力加速度はゼロですが、`result.gravity` には指定値が残ります。
`status` が `"ok"` でも `diagnostics.messages` を確認してください。
[直接解の適用範囲](../docs_jp/public_api.md#direct-cowling-rayleigh-dispersion)も参照してください。

<a id="bed-warning"></a>

## 7. モード番号を確認できても速度の精度が不確かな場合

```sh
python -m examples.seabed_warnings
```

[seabed_warnings.py](../examples/seabed_warnings.py) では、高速度層の下に低速度層がある
モデルを周期 4 秒で計算します。狭い速度区間の両端でモード番号の変化を確認できますが、
海底での残差が許容値を超えるため `ConvergenceWarning` が出ます。残差（ppm）や区間幅から
速度誤差の上限は求められません。

`solution.warning_reason` が `"bed_residual_exceeded"` のときは、出力ごとに扱いが異なります。

- **位相速度**には根を挟む区間の下端の有限値が入ります。
  `d26.compute_mode_count(solution)` は指定番号を返しますが、位相速度の収束状態は
  `"not_converged"` です。
- **H/V** は要求しても欠損します。
- **群速度**の有無は `solution.diagnostics.availability["group_velocity"]` で確認します。
  値が得られても、区間両端での安定性を確認しただけで、精度は保証されません。
- **派生計算**では、この解から固有関数、エネルギー積分、微分、重力補正を求めることはできません。

最後に、`strict=True` で位相速度だけを再計算します。海底での残差が許容値を超えると、
警告の代わりに `not_converged` エラーが発生します。群速度と Rayleigh 波の H/V は、
根が十分な精度で求まっても strict 判定に通らないため除外します。
[海底での残差に対する警告](../docs_jp/public_api.md#seabed-residual-warnings)も参照してください。

## 例の検証

```sh
python -m pytest -q tests/python/test_examples.py
```

同じスクリプトの計算部分を実行し、速度の範囲、指定精度での収束、二次近似の改善を
確認します。堆積層の Vs を変えて連成根を求め直し、D/P の差分と層積分も比較します。
重力補正量、直接解の速度、警告時の診断も確認します。
これらは通常の `tests/python` 回帰テストにも含まれます。
過去の固定データの再集計・図の再描画は [paper/README.md](../paper/README.md) を参照してください。

<a id="advanced"></a>

## 高度な利用

出力量、微分座標、対応範囲は [共通公開API](../docs_jp/public_api.md)、計算法ごとの
直接呼び出しは [低水準API](../docs_jp/lowlevel_api.md) に記載しています。
逆解析用の `disper26_inv.ForwardEngine` は共通APIとは別の用途別入口です。
こちらはSciPyも使用するため、`python -m pip install '.[inversion]'`
で依存を用意してください。実装は [engine.py](../inversion/disper26_inv/engine.py)、
パラメータ化は [model.py](../inversion/disper26_inv/model.py) を参照できます。
