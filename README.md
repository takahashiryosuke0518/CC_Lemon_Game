# CCレモンゲーム

WindowsのWebカメラとYOLO11n-poseでプレイヤーの姿勢を認識し、CPUと対戦するゲームです。

## 遊び方

Spaceで開始し、「3・2・1」の最後までポーズを保ちます。

- チャージ：両手を腰の横に構える。エネルギーが1増える。
- ガード：両手を顔の前に上げる。相手の攻撃を防ぐ。
- 攻撃：両手を近づけてカメラに向かって突き出す。エネルギーを1消費する。

攻撃がチャージに当たると勝敗が決まります。判定が安定しない場合やエネルギー不足の場合は、同じラウンドをやり直します。Rでリセット、QまたはEscで終了します。

## 使用技術と起動方法

Python、OpenCV、NumPy、Ultralytics YOLO11n-poseを使用します。[Ultralyticsの公式リリース](https://github.com/ultralytics/assets/releases/tag/v8.3.0)から取得した yolo11n-pose.pt をリポジトリ直下に置き、PowerShellで以下を実行します。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe source\cpu_battle.py
```

## 現状の課題

カメラとの距離によって、同じポーズでも認識しづらい場合があります。今後は距離を変えてポーズの測定例を増やし、判定条件を見直します。
