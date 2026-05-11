# マネ『フォリー＝ベルジェールのバー』幾何学的解析シミュレーター

## セットアップと起動方法

```bash
# 依存ライブラリのインストール
pip install -r requirements.txt

# アプリの起動
streamlit run manet_bar_simulator.py
```

ブラウザで http://localhost:8501 が自動的に開きます。

## 機能

- **Sidebar**: マネの視点 (X/Y/Z/Yaw/Pitch)、各人物の身長・Z座標スライダー
- **Parkモデル・プリセットボタン**: Malcolm Park氏の文献値にワンクリックリセット
- **2D投影図タブ**: 絵画座標系での Ground Truth（赤）vs シミュレーション（青）比較
- **3D俯瞰図タブ**: XZ平面での反射光線可視化 + 3Dスキャッタープロット
- **詳細データタブ**: 全座標・ピクセル誤差テーブル・RMSE
