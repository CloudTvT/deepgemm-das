# DeepGEMM PR 提交流程

## 所有人从个人 fork 提交

1. 在 [DeepGEMM 仓库](https://github.com/HYGON-AI/deepgemm-das) 点击 **Fork**，在自己的 fork 中建分支并提交改动。
2. 在 GitHub 提 PR。目标选 **HYGON-AI/deepgemm-das 的 main**，来源选自己 fork 里的开发分支。
3. 等 **Quality Gate** 自动运行。代码准备好、分支也已同步最新 main 后，请维护者给这版代码贴 `run-hygon-ci`。

## 为什么要贴 run-hygon-ci？

这个标签是维护者批准 **当前这版代码**使用自建 Runner 的信号。维护者在 PR 右侧 **Labels** 中添加 `run-hygon-ci` 后，CI 才会开始 wheel 编译和 HCU 算子测试。即使有人在主仓库建分支提 PR，编译和 HCU 测试也要先贴这个标签。

开发过程中如果暂时只看 Quality Gate，可以先不贴。准备合入时，请维护者为当前提交贴标签，并在 **Checks** 里确认这一轮的 `CI Gate` 通过。标签通常会在一轮结束后自动移除。 [DeepGEMM CI 配置](../.github/workflows/ci.yml)

## 出现 Update branch 时怎么做？

`Update branch` 表示 main 有了这笔 PR 还没同步的提交。点它会把最新 main 合进你的 PR 分支，让 CI 验证两边的改动能否一起工作。 [GitHub 更新分支说明](https://docs.github.com/en/pull-requests/how-tos/create-pull-requests/keeping-your-pull-request-in-sync-with-the-base-branch)

1. **先点 Update branch。** 如果 GitHub 提示有合并冲突，由 PR 作者解决冲突后推送。
2. **再请维护者贴标签。** 更新会产生新的提交，Quality Gate 会自动重跑。编译和 HCU 测试需要给新提交再贴一次 `run-hygon-ci`。如果旧标签还在，先移除再添加。
3. **检查和评审通过后合入。** 当前版本的 Quality Gate、wheel 编译和 HCU 算子测试都通过，再由维护者合入 main。

**记住顺序：有 Update branch 就先更新，再贴标签跑 CI。**
