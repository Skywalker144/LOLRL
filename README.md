# 环形竞技场

六级 1v1 研究环境，支持 13 位英雄的镜像与跨英雄对局。默认擂台半径 **1000 码**，起始间距 650–950 码。裁判以 30 Hz 推进，策略以 15 Hz 决策，每席观察到的对手公开状态延迟 200 ms。跨英雄对局超时后按剩余生命比例判胜。 [13 英雄机制](spec/ROSTER13.md)

训练、固定种子评测、回放与本地人机共用一个 C++17/OpenMP 扩展。浏览器内的原创 3D 表现由裁判快照驱动。多英雄观测、快照和权重接口见 [多英雄接口契约](spec/MULTI_CHAMPION_CONTRACT.md)。

## 启动

默认使用 `/home/sky/miniconda3/bin/conda` 的 `pytorch` 环境，可通过 `LOLRL_CONDA` 覆盖 Conda 路径。需要 g++、PyTorch、NumPy、SciPy、Matplotlib 和 pytest。Web 在启动前需要 aiohttp，可从本地 wheel 目录离线安装到 `.deps/`。

```bash
/home/sky/miniconda3/bin/conda run --no-capture-output -n pytorch python -m pip install \
  --no-index --find-links /path/to/wheels --target .deps -r web/requirements.txt
```

```bash
./scripts/build.sh
./scripts/benchmark.sh --envs 4096
./scripts/web.sh
```

浏览器打开 [127.0.0.1:8765](http://127.0.0.1:8765)。开始对局时进入全屏。镜头为固定 56° 俯仰和 40° 垂直 FOV，画面中心默认横向覆盖 2300 码，滚轮可在约 1100–2400 码之间平滑缩放。按住空格跟随己方，松开后鼠标移至屏幕边缘平移镜头。回放可切换跟随双方或看擂台中心。

首次打开会预选 `RUNS_DIR` 中最近写入的训练检查点。目录里没有权重时，可在对手列表中手动选择脚本对手。

右键走位或点选攻击，按 `A` 后左键执行指针附近攻击移动。在敌方选择范围或距对手 280 码以内点击时锁敌追击，点击远处地面时向该坐标攻击移动。底栏的「一键 A 快捷攻击移动」启用后可省略左键，并保存在浏览器。瞄准圈半径为普攻边到边射程加自身碰撞半径，普通为 240 码，被动就绪为 290 码，裁判仍按双方半径计算最大中心距。`Q W E R F` 朝指针智能施法，`S` 停止。

3D 场景、着色器与默认美术随应用本地提供，实时对局与回放均无需浏览器外网请求。大厅可分别选择己方和对手。检查点对手的可选英雄由其训练配置决定。训练生成的检查点和回放自动出现在目录中。Web 支持 `HOST`、`PORT`、`DEVICE`、`RUNS_DIR`、`ARENA_SPEC` 和 `--assets`。本地模型和图标导入方式见 [英雄插件与资产管线](web/static/champions/README.md)。

## 训练与恢复

```bash
./scripts/run.sh
tmux new-session -d -s lolrl-all-13 -c /home/sky/RL/LOLRL ./scripts/run.sh
tmux attach -t lolrl-all-13
```

`run.sh` 默认对 13 英雄池做无限 CUDA 自对弈，输出至 `runs/all-champions-v6`。按 `Ctrl+C` 后等待本轮结束，脚本会保存训练状态、最新策略和图表。再次执行同一条 `run.sh` 命令时，自动续训使用已保存的配方、参数表、种子和评测设置。

```bash
./scripts/train.sh --out runs/aatrox-default --device cuda --envs 512 --updates 1500 --champions aatrox
./scripts/train.sh --out runs/experiment-all --device cuda --envs 512 --updates 1500 --champions all
./scripts/train.sh --out runs/experiment-all --device cuda --updates 1500 --resume
```

`--updates` 是累计目标，`--hours` 是累计运行时长上限。CUDA 默认开启 BF16，`--compile` 开启 PyTorch 编译。`--champions aatrox,darius` 在每局随机交换两名斗士的席位。用 `--set key=value` 覆盖训练配方，用 `--spec`、`--radius`、`--delay-ms`、`--limit` 和 `--decision-ticks` 配置规则。续训沿用相同出战规则、训练配方和评测种子。 [Recipe 源码](ataraxos/learning.py)

默认配方启用分头 RIPO、算术混合反向 KL（`mix_rev`）、特权 Critic 和 PFSP。前 50 轮对均匀分布做退火正则化，随后选取最接近当前更新轮次 50%、75%、90% 的历史快照作为磁铁，并对低于目标的条件策略熵施加惩罚。每 100 轮采集归档快照，分层保留最多 64 个，新对局每轮从最多 6 个历史对手中选择。`./scripts/run_1v1.sh` 使用同一架构训练剑魔镜像，输出至 `runs/aatrox-1v1-v6`。Actor 通过实体注意力、对位 FiLM 和两层残差 LSTM 编码延迟观测，再依次选择命令、方向和距离。各命令的方向使用独立的投影权重。Critic 同时读取即时观测和 Actor 的可见性、延迟与动作上下文。剑魔镜像的对手快照与评测每 50 轮，图和检查点每 25 轮，回放每 75 轮。向训练 Python 进程发送 `SIGTERM` 会在当前更新结束后保存。

`training.pt` 保存优化器、部署 EMA、磁铁、Critic、近期和归档对手、活跃对手名单、PFSP 统计、裁判状态、压缩观测前缀、LSTM 的 `h/c` 及 RNG。`snapshots/` 保存可部署的 EMA，沿用 v5 权重格式。`logs/` 记录逐轮训练与固定开局双向换边评测，`plots/` 和 `replays/` 定期更新。全局 Bradley–Terry Elo 由历次历史对局联合拟合，初始评测节点定为 1000。胜率图用实际获胜局数计算 Wilson 区间，得分率将平局记为 0.5。

## 配方对照与锦标赛

`./scripts/ab_magnet.sh` 顺序运行同配方的 `mix_rev` 和 `emagnet_rev` 剑魔镜像实验。每组默认训练 3000 轮，可通过 `UPDATES` 覆盖。结束后将快照、脚本对手和可用的 v5 基线纳入锦标赛，报告写入 `runs/ab-tournament/`。

以下三次训练使用相同的种子和对手设置。前两次对照 PPO 与 RIPO，后两次固定 RIPO 来比较磁铁。

```bash
common=(--device cuda --envs 512 --updates 1500 --champions aatrox --seed 42
        --no-privileged-critic --no-pfsp --set archive_size=0 --set historical=0.2)
./scripts/train.sh "${common[@]}" --out runs/ablation-ppo --algo ppo --magnet-mode uniform
./scripts/train.sh "${common[@]}" --out runs/ablation-ripo --algo ripo --magnet-mode uniform
./scripts/train.sh "${common[@]}" --out runs/ablation-emagnet --algo ripo --magnet-mode emagnet_fwd
./scripts/tournament.sh runs/ablation-ppo runs/ablation-ripo runs/ablation-emagnet \
  --champions aatrox --bots AggressiveQE,KiteAndAA --device cuda --pairs 24 --out runs/ablation-tournament
```

锦标赛接受 `.pt` 文件或运行目录。目录默认选最新快照，可用 `--round` 选择轮次。每组对局复用同一批种子并交换场上席位。输出包括 `tournament.json` 和 `heatmap.png`，以及 Bradley–Terry Elo、经验纳什权重、最差对局得分和最大可利用度。

## 验证

```bash
./scripts/build.sh
/home/sky/miniconda3/bin/conda run --no-capture-output -n pytorch \
  python -m pytest -q tests/test_arena.py tests/test_champions.py tests/test_champions_assassins.py \
    tests/test_champions_mages.py tests/test_learning.py tests/test_assets.py tests/test_tournament.py
```

浏览器测试需要运行中的本地服务、aiohttp 和已安装 Chromium 的 Playwright。可用以下命令启动独立验收服务。

```bash
mkdir -p /tmp/lolrl-web-check/assets
RUNS_DIR=/tmp/lolrl-web-check/runs ./scripts/web.sh --assets /tmp/lolrl-web-check/assets
```

在另一终端执行测试。截图默认写入 `/tmp/lolrl-web-screenshots`，可用 `LOLRL_TEST_SCREENSHOTS` 覆盖。

```bash
PYTHONPATH="$PWD/.deps" LOLRL_TEST_URL=http://127.0.0.1:8765 \
  LOLRL_TEST_RUNS=/tmp/lolrl-web-check/runs LOLRL_TEST_ASSETS=/tmp/lolrl-web-check/assets \
  /home/sky/miniconda3/bin/conda run --no-capture-output -n pytorch \
  python -m pytest -q tests/test_web.py
```
