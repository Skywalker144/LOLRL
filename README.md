# 环形竞技场

六级近战镜像 1v1 研究环境。默认擂台半径 **1000 码**，起始间距 650–950 码。裁判以 30 Hz 推进，策略以 15 Hz 决策，每席观察到的对手公开状态延迟 200 ms。胜负由击杀或 60 秒时的剩余生命决定。

训练、固定种子评测、回放与本地人机共用一个 C++17/OpenMP 扩展。浏览器内的两枚原创棋子由裁判快照驱动。参数表、来源与近似项见 [spec/MECHANICS.md](spec/MECHANICS.md)。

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

浏览器打开 [127.0.0.1:8765](http://127.0.0.1:8765)。先选择对手、策略和对局速度，开始对局时进入全屏。按 `V` 或点画面左上角，在实时对决和回放中切换 2D 俯视或 56° 透视。按住空格跟随己方，松开后鼠标移至屏幕边缘平移镜头，滚轮可调节视野。右键移动或攻击，按 `A` 后左键确认攻击移动，`Q W E R F` 朝鼠标位置智能施法，`S` 停止。底部技能栏显示己方冷却与生命值。

2D 视角的垂直视野为 760–1280 码。透视视角使用 56° 俯仰与 40° 垂直视角，16:9 下最大视距的画面中心横向覆盖 2250 码。滚轮只能在设定范围内缩放，切换视角无需重开。视角偏好保存在浏览器。界面与战斗特效由本地代码绘制，全程无音效和运行时外网依赖。训练生成的检查点和回放自动出现在目录中。Web 支持 `HOST`、`PORT`、`DEVICE`、`RUNS_DIR` 和 `ARENA_SPEC`。脚本对手使用指定的参数表，模型对手使用检查点里的规则。

## 训练与恢复

```bash
./scripts/train.sh --out runs/experiment --updates 1500
./scripts/train.sh --out runs/experiment --updates 1500 --resume
```

`--updates` 是累计目标，`--hours` 是累计运行时长上限。CUDA 默认开启 BF16，`--compile` 开启 PyTorch 编译。可用 `--set key=value` 覆盖 [Recipe](ataraxos/learning.py) 的参数，使用 `--spec`、`--radius`、`--delay-ms`、`--limit` 和 `--decision-ticks` 配置规则。续训沿用相同出战规则、训练配方和评测种子。

默认 1500 次更新，末轮到达学习率和磁铁退火尾值。快照与评测每 50 轮，图和检查点每 25 轮，回放每 75 轮。W 梯形版正式训练位于 `runs/mirror-v2-1500`。旧运行位于 `runs/mirror-5090-8h`。向训练 Python 进程发送 `SIGTERM` 会在当前更新结束后保存。

后台会话为 `lolrl-v2-1500`，可用 `tmux attach -t lolrl-v2-1500` 查看。

```bash
./scripts/train.sh --out runs/mirror-v2-1500 --resume
```

`training.pt` 包含优化器、EMA、活跃冻结对手、裁判状态、每席 GRU 时序及 RNG。`snapshots/` 保存可部署的 EMA。`logs/` 记录逐轮训练与固定开局双向换边评测，`plots/` 和 `replays/` 定期更新。胜率图的 Wilson 区间以实际获胜局数为二项计数，得分率另将平局记 0.5。历史评测以快照对阵的零和收益矩阵求解有限策略池均衡，附带末轮 EMA 对池内对手的最大可利用收益。这个指标的范围是已评测的历史策略池。

## 验证

```bash
./scripts/build.sh
/home/sky/miniconda3/bin/conda run --no-capture-output -n pytorch \
  python -m pytest -q tests/test_arena.py tests/test_learning.py
```

浏览器测试需要运行中的本地服务、aiohttp 和已安装 Chromium 的 Playwright。为测试服务指定一个空的 `RUNS_DIR`，在另一终端运行：

```bash
PYTHONPATH="$PWD/.deps" LOLRL_TEST_URL=http://127.0.0.1:8765 \
  LOLRL_TEST_RUNS=/tmp/lolrl-web-check \
  /home/sky/miniconda3/bin/conda run --no-capture-output -n pytorch \
  python -m pytest -q tests/test_web.py
```
