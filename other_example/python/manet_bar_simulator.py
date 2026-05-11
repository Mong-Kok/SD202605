"""
マネ『フォリー＝ベルジェールのバー』
幾何学的解析・インタラクティブ・シミュレーター
Malcolm Park氏の先行研究に基づく実装
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────
# 定数
# ─────────────────────────────────────────────
CANVAS_W, CANVAS_H = 2536, 1858

# Ground Truth（赤点）— キャンバス座標
GT = {
    "Woman_real_head":  np.array([1238,  55]),
    "Woman_mirror_head":np.array([2132, 131]),
    "Man_mirror_head":  np.array([2409,  89]),
    "Table_far_corner": np.array([ 504, 1158]),
    "Table_near_corner":np.array([ 299, 1388]),
}

# Parkモデル デフォルト値
PARK_DEFAULTS = dict(
    manet_x   = 3.17,
    manet_y   = 1.55,
    manet_z   = 2.74,
    manet_yaw = 60.0,
    manet_pitch= -15.0,
    woman_h   = 1.55,
    woman_z   = 0.75,
    man_h     = 1.75,
    man_z     = 0.30,
    table_y   = 0.914,
)

# ─────────────────────────────────────────────
# ユーティリティ
# ─────────────────────────────────────────────

def rotation_matrix(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Yaw（Y軸周り）→ Pitch（X軸周り）の回転行列（右手系）"""
    y = np.radians(yaw_deg)
    p = np.radians(pitch_deg)
    Ry = np.array([[ np.cos(y), 0, np.sin(y)],
                   [         0, 1,         0],
                   [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1,         0,          0],
                   [0, np.cos(p), -np.sin(p)],
                   [0, np.sin(p),  np.cos(p)]])
    return Rx @ Ry


def project_point(P_world: np.ndarray,
                  cam_pos: np.ndarray,
                  R: np.ndarray,
                  fx: float = 1800.0) -> np.ndarray:
    """
    世界座標 P_world → キャンバス座標（ピクセル）へ透視投影。
    主点 = 画像中心。
    """
    # カメラ座標系へ変換
    P_cam = R @ (P_world - cam_pos)

    # カメラが被写体の後ろにいる場合は無効
    if P_cam[2] <= 0:
        return None

    # 透視除算
    u =  fx * P_cam[0] / P_cam[2] + CANVAS_W / 2
    v = -fx * P_cam[1] / P_cam[2] + CANVAS_H / 2
    return np.array([u, v])


def mirror_point(P: np.ndarray) -> np.ndarray:
    """鏡像: Z を反転（鏡面 Z=0）"""
    m = P.copy()
    m[2] = -m[2]
    return m


def world_points(p):
    """
    スライダー値 p から世界座標上の各点を計算する。
    座標系: X=左右, Y=上, Z=手前（鏡から離れる方向）
    """
    pts = {}

    # バーメイドの実像（鏡の前, X=0 中央付近と仮定）
    pts["woman_real"] = np.array([0.0, p.woman_h, p.woman_z])
    # バーメイドの鏡像
    pts["woman_mirror"] = mirror_point(pts["woman_real"])

    # 男性客（カウンター向こう側、マネと同じ側）
    # 男性の X はマネの X に近いと仮定（同じく右寄り）
    pts["man_real"] = np.array([p.manet_x * 0.9, p.man_h, p.man_z])
    pts["man_mirror"] = mirror_point(pts["man_real"])

    # テーブル（カウンター）の角
    # far corner: 鏡の中に映る奥の角 → 実像位置
    pts["table_far_real"]  = np.array([-1.0, p.table_y, 0.5])
    pts["table_far_mirror"]  = mirror_point(pts["table_far_real"])
    # near corner: 手前
    pts["table_near_real"] = np.array([-1.5, p.table_y, 1.2])
    pts["table_near_mirror"] = mirror_point(pts["table_near_real"])

    return pts


def compute_projections(p):
    cam_pos = np.array([p.manet_x, p.manet_y, p.manet_z])
    R = rotation_matrix(p.manet_yaw, p.manet_pitch)
    pts = world_points(p)
    fx = 1800.0

    proj = {}
    proj["Woman_real_head"]   = project_point(pts["woman_real"],       cam_pos, R, fx)
    proj["Woman_mirror_head"] = project_point(pts["woman_mirror"],      cam_pos, R, fx)
    proj["Man_mirror_head"]   = project_point(pts["man_mirror"],        cam_pos, R, fx)
    proj["Table_far_corner"]  = project_point(pts["table_far_mirror"],  cam_pos, R, fx)
    proj["Table_near_corner"] = project_point(pts["table_near_mirror"], cam_pos, R, fx)
    return proj, pts, cam_pos, R


def rmse(proj: dict) -> float:
    errors = []
    for key, gt in GT.items():
        p_pt = proj.get(key)
        if p_pt is not None:
            errors.append(np.linalg.norm(p_pt - gt) ** 2)
    return np.sqrt(np.mean(errors)) if errors else float("nan")


# ─────────────────────────────────────────────
# Streamlit UI
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="マネ『フォリー＝ベルジェールのバー』幾何学的解析",
    page_icon="🎨",
    layout="wide",
)

st.title("🎨 マネ『フォリー＝ベルジェールのバー』幾何学的解析シミュレーター")
st.caption("Malcolm Park氏の先行研究に基づく空間矛盾の検証ツール（1882年）")

# ── Sidebar ──────────────────────────────────
with st.sidebar:
    st.header("⚙️ パラメータ調整")

    if st.button("🔄 Parkモデル・プリセットにリセット", use_container_width=True):
        for k, v in PARK_DEFAULTS.items():
            st.session_state[k] = v

    # セッション状態の初期化
    for k, v in PARK_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v

    st.subheader("📷 マネ（視点）")
    manet_x    = st.slider("X — 左右オフセット [m]",  0.0, 5.0,  st.session_state.manet_x,    0.01, key="manet_x")
    manet_y    = st.slider("Y — 眼高 [m]",            0.5, 2.5,  st.session_state.manet_y,    0.01, key="manet_y")
    manet_z    = st.slider("Z — 鏡からの距離 [m]",    0.5, 6.0,  st.session_state.manet_z,    0.01, key="manet_z")
    manet_yaw  = st.slider("Yaw — 水平角 [°]",       -90.0,90.0, st.session_state.manet_yaw,  0.5,  key="manet_yaw")
    manet_pitch= st.slider("Pitch — 仰俯角 [°]",     -45.0,45.0, st.session_state.manet_pitch, 0.5, key="manet_pitch")

    st.subheader("👩 バーメイド (Woman)")
    woman_h = st.slider("身長 [m]",           1.2, 2.0, st.session_state.woman_h, 0.01, key="woman_h")
    woman_z = st.slider("Z — 鏡からの距離 [m]", 0.1, 2.0, st.session_state.woman_z, 0.01, key="woman_z")

    st.subheader("🎩 男性客 (Man)")
    man_h = st.slider("身長 [m]",           1.4, 2.2, st.session_state.man_h, 0.01, key="man_h")
    man_z = st.slider("Z — 鏡からの距離 [m]", 0.1, 3.0, st.session_state.man_z, 0.01, key="man_z")

    st.subheader("🍊 テーブル / カウンター")
    table_y = st.slider("Y — 天板高さ [m]", 0.5, 1.5, st.session_state.table_y, 0.01, key="table_y")

# パラメータをネームスペースとしてまとめる
class Params:
    pass

p = Params()
p.manet_x    = manet_x
p.manet_y    = manet_y
p.manet_z    = manet_z
p.manet_yaw  = manet_yaw
p.manet_pitch= manet_pitch
p.woman_h    = woman_h
p.woman_z    = woman_z
p.man_h      = man_h
p.man_z      = man_z
p.table_y    = table_y

# 計算
proj, pts, cam_pos, R = compute_projections(p)
error_rmse = rmse(proj)

# ── メインパネル ──────────────────────────────
col_metrics, col_spacer = st.columns([3, 1])

with col_metrics:
    st.subheader("📊 リアルタイム誤差メトリクス")
    metric_cols = st.columns(len(GT) + 1)
    for i, (key, gt) in enumerate(GT.items()):
        p_pt = proj.get(key)
        if p_pt is not None:
            err = np.linalg.norm(p_pt - gt)
            metric_cols[i].metric(key.replace("_", " "), f"{err:.0f} px")
        else:
            metric_cols[i].metric(key.replace("_", " "), "範囲外")
    metric_cols[-1].metric("🎯 RMSE", f"{error_rmse:.1f} px", delta=None)

st.divider()

tab1, tab2, tab3 = st.tabs(["🖼️ 2D投影図", "🗺️ 3D 俯瞰図 (XZ平面)", "📐 詳細データ"])

# ─── Tab 1: 2D Projection ───────────────────
with tab1:
    st.subheader("2D 透視投影 — 絵画座標との比較")
    st.caption("🔴 Ground Truth（絵画上の実測値）　🔵 シミュレーション結果")

    fig2d = go.Figure()

    # 絵画の枠
    fig2d.add_shape(type="rect",
                    x0=0, y0=0, x1=CANVAS_W, y1=CANVAS_H,
                    line=dict(color="gray", width=2),
                    fillcolor="rgba(245,230,200,0.15)")

    # 鏡のエリアを示す縦線（画面中央より右が鏡）
    fig2d.add_shape(type="line",
                    x0=CANVAS_W*0.45, y0=0, x1=CANVAS_W*0.45, y1=CANVAS_H,
                    line=dict(color="steelblue", width=1, dash="dot"))
    fig2d.add_annotation(x=CANVAS_W*0.45, y=80, text="← 実像 | 鏡像 →",
                         showarrow=False, font=dict(color="steelblue", size=12))

    # Ground Truth（赤）
    for key, gt in GT.items():
        fig2d.add_trace(go.Scatter(
            x=[gt[0]], y=[CANVAS_H - gt[1]],
            mode="markers+text",
            marker=dict(color="red", size=14, symbol="circle",
                        line=dict(color="darkred", width=2)),
            text=[key.replace("_", "<br>")],
            textposition="top center",
            textfont=dict(size=9, color="darkred"),
            name=f"GT: {key}",
            legendgroup="gt",
            legendgrouptitle_text="Ground Truth 🔴" if key == list(GT.keys())[0] else None,
        ))

    # シミュレーション（青）+ 誤差線
    for key, gt in GT.items():
        p_pt = proj.get(key)
        if p_pt is not None:
            px, py = p_pt[0], CANVAS_H - p_pt[1]
            gx, gy = gt[0], CANVAS_H - gt[1]
            # 誤差線
            fig2d.add_shape(type="line",
                            x0=gx, y0=gy, x1=px, y1=py,
                            line=dict(color="orange", width=1.5, dash="dash"))
            fig2d.add_trace(go.Scatter(
                x=[px], y=[py],
                mode="markers",
                marker=dict(color="royalblue", size=12, symbol="diamond",
                            line=dict(color="navy", width=2)),
                name=f"Sim: {key}",
                legendgroup="sim",
                legendgrouptitle_text="シミュレーション 🔵" if key == list(GT.keys())[0] else None,
            ))

    fig2d.update_layout(
        xaxis=dict(range=[0, CANVAS_W], title="X [px]", showgrid=False),
        yaxis=dict(range=[0, CANVAS_H], title="Y [px]", showgrid=False,
                   scaleanchor="x", scaleratio=1),
        height=600,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="#1a1a2e",
        plot_bgcolor="#2d1b00",
        font=dict(color="white"),
        legend=dict(bgcolor="rgba(0,0,0,0.5)", bordercolor="gray", borderwidth=1),
    )

    # キャンバス枠の装飾
    fig2d.add_annotation(x=CANVAS_W/2, y=CANVAS_H - 30,
                         text=f"キャンバス: {CANVAS_W} × {CANVAS_H} px",
                         showarrow=False, font=dict(size=11, color="lightgray"))
    st.plotly_chart(fig2d, use_container_width=True)

# ─── Tab 2: 3D Top-down ─────────────────────
with tab2:
    st.subheader("3D 俯瞰図（XZ 平面）— 反射光線の可視化")

    fig3d = go.Figure()

    # 鏡面（Z=0 ライン）
    x_range = [-3, 5]
    fig3d.add_shape(type="line",
                    x0=x_range[0], y0=0, x1=x_range[1], y1=0,
                    line=dict(color="silver", width=3))
    fig3d.add_annotation(x=x_range[1], y=0, text="鏡面 (Z=0)",
                         showarrow=False, font=dict(color="silver", size=12), xanchor="left")

    def plot_reflection_ray(fig, real_pt, mirror_pt, cam, label, color):
        """実像 → 鏡面交点 → 虚像 → 視点 の反射光線"""
        # 鏡面上の交点を線形補間で求める
        # 実像と視点を結ぶ線が Z=0 を切る点
        # （XZ平面での2D計算）
        rx, rz = real_pt[0], real_pt[2]
        cx, cz = cam[0], cam[2]
        if abs(rz - cz) < 1e-6:
            return
        t = rz / (rz - cz)  # Z=0 での t
        ix = rx + t * (cx - rx)  # 交点 X

        # 実像 → 鏡面交点
        fig.add_trace(go.Scatter(
            x=[rx, ix], y=[rz, 0],
            mode="lines", line=dict(color=color, width=1.5, dash="dot"),
            name=f"{label} 実像→鏡", showlegend=False))
        # 鏡面交点 → 視点
        fig.add_trace(go.Scatter(
            x=[ix, cx], y=[0, cz],
            mode="lines", line=dict(color=color, width=2),
            name=f"{label} 鏡→視点", showlegend=False))
        # 虚像（Z<0 領域）
        fig.add_trace(go.Scatter(
            x=[mirror_pt[0]], y=[mirror_pt[2]],
            mode="markers", marker=dict(color=color, size=10, symbol="square",
                                        line=dict(color="white", width=1)),
            name=f"{label} 鏡像", showlegend=True))
        # 実像
        fig.add_trace(go.Scatter(
            x=[rx], y=[rz],
            mode="markers+text", marker=dict(color=color, size=12, symbol="circle"),
            text=[label], textposition="top right",
            textfont=dict(size=10),
            name=f"{label} 実像", showlegend=True))

    # バーメイド
    plot_reflection_ray(fig3d,
                        pts["woman_real"], pts["woman_mirror"], cam_pos,
                        "バーメイド", "#ff6b9d")
    # 男性客
    plot_reflection_ray(fig3d,
                        pts["man_real"], pts["man_mirror"], cam_pos,
                        "男性客", "#ffd700")

    # カウンター（テーブル角）
    for name_, key in [("テーブル奥", "table_far_real"), ("テーブル手前", "table_near_real")]:
        pt = pts[key]
        fig3d.add_trace(go.Scatter(
            x=[pt[0]], y=[pt[2]],
            mode="markers+text",
            marker=dict(color="#90ee90", size=10, symbol="diamond"),
            text=[name_], textposition="top right",
            name=name_))

    # マネ（視点）
    fig3d.add_trace(go.Scatter(
        x=[cam_pos[0]], y=[cam_pos[2]],
        mode="markers+text",
        marker=dict(color="white", size=16, symbol="star",
                    line=dict(color="orange", width=2)),
        text=["マネ（視点）"], textposition="top left",
        name="マネ（視点）"))

    # Yaw 方向の矢印
    yaw_rad = np.radians(manet_yaw)
    arrow_len = 1.0
    fig3d.add_annotation(
        x=cam_pos[0] - arrow_len * np.sin(yaw_rad),
        y=cam_pos[2] - arrow_len * np.cos(yaw_rad),
        ax=cam_pos[0], ay=cam_pos[2],
        xref="x", yref="y", axref="x", ayref="y",
        arrowhead=2, arrowwidth=2, arrowcolor="orange",
        text="視線方向")

    # Z<0 領域（鏡の裏）をシェード
    fig3d.add_shape(type="rect",
                    x0=x_range[0], y0=-3, x1=x_range[1], y1=0,
                    fillcolor="rgba(100,150,255,0.08)",
                    line=dict(width=0))
    fig3d.add_annotation(x=0, y=-1.5, text="鏡の裏（虚像空間）",
                         showarrow=False, font=dict(color="rgba(150,180,255,0.7)", size=11))

    fig3d.update_layout(
        xaxis=dict(title="X [m] (左右)", range=x_range, showgrid=True,
                   gridcolor="rgba(255,255,255,0.1)"),
        yaxis=dict(title="Z [m] (鏡からの距離)", range=[-3, 5],
                   showgrid=True, gridcolor="rgba(255,255,255,0.1)"),
        height=600,
        paper_bgcolor="#1a1a2e",
        plot_bgcolor="#12121f",
        font=dict(color="white"),
        legend=dict(bgcolor="rgba(0,0,0,0.5)"),
        title=dict(text="俯瞰図（Y軸方向から見下ろし）— 右手座標系、鏡面 Z=0",
                   font=dict(color="lightgray", size=13)),
    )
    st.plotly_chart(fig3d, use_container_width=True)

    # 3Dスキャッタープロット（補助）
    st.subheader("3D 透視図")
    all_pts = {
        "マネ（視点）": cam_pos,
        "バーメイド（実）": pts["woman_real"],
        "バーメイド（虚）": pts["woman_mirror"],
        "男性客（実）":  pts["man_real"],
        "男性客（虚）":  pts["man_mirror"],
        "テーブル奥（実）": pts["table_far_real"],
        "テーブル奥（虚）": pts["table_far_mirror"],
    }
    colors_3d = ["white","#ff6b9d","#ffb3d0","#ffd700","#ffe77a","#90ee90","#c5f5c5"]
    symbols_3d = ["cross","circle","square","circle","square","diamond","diamond"]

    fig3dscatter = go.Figure()
    for (label, pt), col, sym in zip(all_pts.items(), colors_3d, symbols_3d):
        fig3dscatter.add_trace(go.Scatter3d(
            x=[pt[0]], y=[pt[2]], z=[pt[1]],
            mode="markers+text",
            marker=dict(color=col, size=8, symbol=sym),
            text=[label], name=label,
        ))

    # 鏡面（Z=0 平面）
    xs = np.linspace(-2, 4, 3)
    ys_3d = np.linspace(0, 2.5, 3)
    X_, Y_ = np.meshgrid(xs, ys_3d)
    Z_ = np.zeros_like(X_)
    fig3dscatter.add_trace(go.Surface(
        x=X_, y=Z_, z=Y_,
        colorscale=[[0,"rgba(150,180,255,0.2)"],[1,"rgba(150,180,255,0.2)"]],
        showscale=False, name="鏡面"))

    fig3dscatter.update_layout(
        scene=dict(
            xaxis_title="X [m]",
            yaxis_title="Z [m]",
            zaxis_title="Y [m] (高さ)",
            bgcolor="#12121f",
        ),
        paper_bgcolor="#1a1a2e",
        font=dict(color="white"),
        height=500,
    )
    st.plotly_chart(fig3dscatter, use_container_width=True)

# ─── Tab 3: 詳細データ ───────────────────────
with tab3:
    st.subheader("📐 詳細データ — 全座標・誤差一覧")

    # 世界座標
    st.markdown("#### 世界座標（メートル）")
    world_data = []
    for label, pt in [
        ("マネ（視点）",     cam_pos),
        ("バーメイド（実像頭頂）", pts["woman_real"]),
        ("バーメイド（鏡像頭頂）", pts["woman_mirror"]),
        ("男性客（実像頭頂）",    pts["man_real"]),
        ("男性客（鏡像頭頂）",    pts["man_mirror"]),
    ]:
        world_data.append({"ポイント": label,
                           "X [m]": f"{pt[0]:.3f}",
                           "Y [m]": f"{pt[1]:.3f}",
                           "Z [m]": f"{pt[2]:.3f}"})
    st.table(world_data)

    # 投影誤差
    st.markdown("#### 投影誤差（ピクセル）")
    err_data = []
    for key, gt in GT.items():
        p_pt = proj.get(key)
        if p_pt is not None:
            err = np.linalg.norm(p_pt - gt)
            err_data.append({
                "特徴点": key.replace("_", " "),
                "GT X": int(gt[0]), "GT Y": int(gt[1]),
                "Sim X": f"{p_pt[0]:.1f}", "Sim Y": f"{p_pt[1]:.1f}",
                "誤差 [px]": f"{err:.1f}",
            })
        else:
            err_data.append({
                "特徴点": key.replace("_", " "),
                "GT X": int(gt[0]), "GT Y": int(gt[1]),
                "Sim X": "範囲外", "Sim Y": "範囲外",
                "誤差 [px]": "—",
            })
    st.table(err_data)

    st.metric("🎯 全体 RMSE", f"{error_rmse:.2f} px")

    # カメラパラメータ
    st.markdown("#### カメラパラメータ")
    st.json({
        "位置 (cam_pos)": {"X": cam_pos[0], "Y": cam_pos[1], "Z": cam_pos[2]},
        "Yaw [°]": manet_yaw,
        "Pitch [°]": manet_pitch,
        "回転行列 R": R.tolist(),
    })

    st.divider()
    st.markdown("""
**参考文献**
- Malcolm Park, *"Manet's Bar at the Folies-Bergère: a case of visual paradox"*, 2011.
- 鏡像算出: Z 成分のみ反転（Pz′ = -Pz）。
- 投影式: u = fx·Xc/Zc + W/2、v = -fx·Yc/Zc + H/2 （主点 = 画像中心）。
""")
