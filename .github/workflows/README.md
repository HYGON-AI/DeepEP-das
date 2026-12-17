# HCU CI

DeepEP 的 HCU 打包流水线已从内网 `ci-release` 迁移到 GitHub Actions；HCU 打包和 PR 单测使用独立的 GitHub 工作流，沿用 `HYGON-AI/lightop` / `triton-das` 的 `ready hcu` 触发约定。

## 工作流

- `release-pypi-hcu.yml`：push 到 `main` 时按矩阵构建 wheel，执行 `CIUpload REPAIR` 和 `CIUpload NIGHTLY` 并上报 DashHub；`workflow_dispatch` 只构建并归档 wheel，不发布。
  矩阵与内网 ci-release 一致：`standard`（rockylinux8.6）和 `shca`（ubuntu22.04 + sf_b075），覆盖 DTK 26.10（py3.12，Torch 2.11.0 / 2.13.0）以及 DTK 26.04（py3.10，Torch 2.11.0）。`standard` 使用 `BUILD_ALL_NIC=ON`。
- `pr-test-hcu.yml`：PR 测试，目标分支 `main`。维护员给 PR 打上 `ready hcu` 标签后触发：
  - `build` 在 `hygon-build` 池编译 standard wheel（DTK 26.10、Torch 2.13.0、py3.12）；
  - `test` 在 `hygon-bw1100-8card` 池安装该 wheel，运行 `test_intranode`、`test_low_latency` 两个单机 8 卡测试（EP8，8 进程）。
  - 两个测试脚本本身不改动；`tests/ci/test_pr_single_node.py` 用 pytest 包装这两个脚本（每个脚本一个 testcase），通过 `pytest --junitxml` 生成 `ci-logs/junit.xml` 并上传 `junit-*` artifact；`report` job 在 `hygon-cpu` 上汇总报告写入 job summary，方便在 PR check 详情中查看。
  - PR 推送新提交触发 `synchronize` 时，`revoke` job（`hygon-cpu`，不需要卡）会自动移除 `ready hcu` 标签；维护员复审最新 commit 后需重新打标签才会再次运行。
- `quality-gate.yml`：PR 质量门禁，目标分支 `main`。
- `nightly-test-hcu.yml`：原有跨节点 nightly 测试，继续沿用 `DEEPEP_CI_*` 变量和现有 Docker runner 配置。

## 配置

以下仓库/组织变量和密钥需要配置：

| 名称 | 类型 | 用途 |
| --- | --- | --- |
| `PYPI_URL` | variable | 内网 PyPI / devpi 地址，用于推导各 DTK 版本的 pip 源和 CIUpload 上传 |
| `HARBOR_SITE` | variable | 镜像仓库地址前缀 |
| `RESOURCE_SERVER_URL` | variable | xsc/shca 头文件下载地址 |
| `PYPI_PASSWORD` | secret | `CIUpload NIGHTLY` 上传密码 |

`pr-test-hcu.yml` 使用 `pull_request_target`，以便 fork PR 也能触发并读取仓库/组织变量；它不注入写权限或仓库密码，但会在 `pull_request_target` 中检出并执行 PR 代码。**运行 PR 测试的 ARC 池必须保持隔离、可丢弃，且不要挂载生产凭据或无关的可写目录。** 公开仓库首次启用时，管理员需在 Settings → Actions → rules 中放行 `pull_request_target` 事件，否则运行会 `startup_failure`、不产生任何 job。

## 触发测试

```bash
gh pr edit <PR 号> --repo HYGON-AI/DeepEP-das --add-label "ready hcu"
```

未打该标签的推送不会触发 HCU PR 测试。
