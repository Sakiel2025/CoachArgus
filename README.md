# CoachArgus

CoachArgus 是我们团队共同开发的 [GoalScope 足球视频分析系统](https://github.com/EVANDRAUGHT/football-game) 的改版。它沿用了团队原有的视频分析流程、前后端界面和数据管理模块，并调整了部分算法实现。

## 主要改动

以下改动以 [GoalScope 公开版本](https://github.com/EVANDRAUGHT/football-game/tree/a4a3eb0794dd447609dce7b838178d84864c23b1) 为对照。

### 球场标定与坐标投影

- 使用 DeepLabV3 分割球场标线，将提取的线段和圆弧与标准球场模型对齐，估计图像与球场平面之间的单应矩阵。
- 初次标定时联合优化相机的水平旋转角、俯仰角、滚转角和视场角。后续沿用已有参数时固定视场角，对标定结果做指数平滑，标定失败时用历史矩阵外推。
- 将球员检测框底边中点投影到 105 × 68 米的标准球场。缺少当前帧标定结果时复用最近的有效矩阵，矩阵不可用或投影越界时回退到线性缩放。

### 球员检测与多目标跟踪

- 使用 YOLO 检测球员，外观特征提取改用 OSNet-x0.75，支持加载 SoccerNet 微调权重。
- 保留匈牙利算法，将第一阶段的匹配评分改为检测框交并比（IoU）与外观余弦相似度的加权和。检测位置偏离运动预测过远时，降低匹配得分。
- 全局运动补偿改用相邻时刻的球场标定矩阵估计画面整体位移，替代原先基于稀疏光流的估计方式。

### 足球跟踪

- 将通用检测框跟踪器替换为六维匀加速卡尔曼滤波器，估计足球在图像平面上的位置、速度和加速度。
- 根据检测置信度调整观测噪声，对靠近画面边缘的候选球降权。漏检时逐步衰减速度和加速度，并将预测位置限制在画面内。

### 战术分析

- 对球员的球场坐标做指数平滑。相邻观测间的位置跳变超过 3.5 米时，暂时保留上一位置，最多连续保留 5 次。
- 在战术板上取每条球员轨迹的最后一个位置绘制 Voronoi 图，按最近球员所属球队为各区域着色。

## 团队成员

- [EVANDRAUGHT](https://github.com/EVANDRAUGHT)
- [Sakiel2025](https://github.com/Sakiel2025)
- [karen17tkL](https://github.com/karen17tkL)
- [JZCJ](https://github.com/JZCJ)

## 署名与发布状态

共享系统由 GoalScope 团队共同开发。原项目及其公开记录见 [EVANDRAUGHT/football-game](https://github.com/EVANDRAUGHT/football-game)。

## 本地运行

使用 Python 3.9 或 3.10。建议在虚拟环境中执行以下命令：

```shell
python -m pip install -r backend/requirements.txt
python -m uvicorn --app-dir backend main:app --host 127.0.0.1 --port 9999
```

打开 http://127.0.0.1:9999，可注册或使用游客入口。需要管理后台时，在首次启动前通过环境变量设置 `COACHARGUS_ADMIN_PASSWORD`（至少 12 个字符）。本项目按本地使用配置。

### 自备模型

- 球员检测需要兼容的 `best.pt`，放在仓库根目录。
- 专用足球检测权重文件名为 `football-ball-detection.pt`。
- 深度重识别需单独安装兼容的 Torchreid 并配置 `osnet_x075_soccernet_best.pth`。
- 球场分割需配置 `soccer_pitch_segmentation.pth`、`mean.npy` 和 `std.npy`。缺少分割模型时使用降级路径。

按各模型提供方的许可自行获取权重。
