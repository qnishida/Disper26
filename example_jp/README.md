# Disper26 の練習例

[English edition](../examples/README.md)

例 1〜3 では高水準 API（`import disper26 as d26`）を使い、モデルの作成から分散曲線・固有関数・感度・Hessian の計算までを試します。
例 4 では低水準 API を使って海底コンプライアンスを求めます。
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
既定では最長周期から計算し、入力順に結果を返します。各設定でのモード確認については [共通公開API](../docs_jp/public_api.md) を参照してください。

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

### 同じ球面 Layer-cake モデルから両波種を計算する

固体の密度指数と位相速度（km/s）を出力します。入力の各層から平面の 1 層を作るため、
波種ごとに自動変換と明示的な変換の位相速度は一致します。球面での物性や界面深さに対する
微分が必要な場合は元の球面モデルを渡してください。[EFT の設定と CPS の追加補正](../docs_jp/public_api.md#eft-policies)
も参照してください。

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
Romberg の最大レベル `Options.max_steps` ごとに計算結果を表示します。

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
層番号 `-1` は半無限層です。このモデルと周期で堆積層全体の Vs を一様に変えた場合、
D/P の微分は外部重力波で +0.100976 s/GPa、Rayleigh 波で −0.004056 s/GPa です。

## 例の検証

```sh
python -m pytest -q tests/python/test_examples.py
```

同じスクリプトの計算部分を実行し、速度の範囲、指定精度での収束、二次近似の改善を
確認します。堆積層の Vs を変えて連成根を求め直し、D/P の差分と層積分も比較します。
通常の `tests/python` 回帰テストにも含まれます。
過去の固定データの再集計・図の再描画は [paper/README.md](../paper/README.md) を参照してください。

<a id="advanced"></a>

## 高度な利用

出力量、微分座標、対応範囲は [共通公開API](../docs_jp/public_api.md)、計算法ごとの
直接呼び出しは [低水準API](../docs_jp/lowlevel_api.md) に記載しています。
逆解析用の `disper26_inv.ForwardEngine` は共通APIとは別の用途別入口です。
こちらはSciPyも使用するため、`python -m pip install '.[inversion]'`
で依存を用意してください。実装は [engine.py](../inversion/disper26_inv/engine.py)、
パラメータ化は [model.py](../inversion/disper26_inv/model.py) を参照できます。
