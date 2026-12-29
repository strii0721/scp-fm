# Pop-FM 架构沿革

同一架构可以有多次实验。修改维度、训练目标、统计量或抽样方式时，沿用架构名，用实验编号记录改动。只有保留群体信息或恢复细胞的基本方法改变时，才启用下一个字母。

旧 gamma 的一次生成解码器已并入 alpha，旧 delta 的分组方法已并入 beta。下表按实验内容说明继承关系。原名只用于核对历史提交。各实验的编号、输入及评价规则保持不变。

当前解码目标是 log1p 空间的连续表达分布。历史整数计数实验保留原来的判定。delta 作为对照，使用了群体向量之外的额外记录。

## alpha · 学习细胞特征

[架构分支](https://github.com/strii0721/scp-fm/tree/arch/pop-fm/alpha) · [源代码](src/nn/pop_fm/alpha)

| 代表实验 | 这一步的改动 | 原名与原提交 | 合并提交 |
| --- | --- | --- | --- |
| EXP_001 | 训练编码器，用多个参考中心汇总细胞特征，再逐步生成表达谱。 | alpha · [f15f786](https://github.com/strii0721/scp-fm/commit/f15f786f88e205c80de9c21d1a93712bcbe37803) | [8469edc](https://github.com/strii0721/scp-fm/commit/8469edcfb96b91eedc534b4525d96f9235d15f6d) |
| EXP_009 | 沿用编码器，改为一次生成。EXP_009 固定编码器，EXP_019 联合训练。 | gamma · [63b74d9](https://github.com/strii0721/scp-fm/commit/63b74d950db6b7e6991c928ee2b284fd37e7b8fa) | [8469edc](https://github.com/strii0721/scp-fm/commit/8469edcfb96b91eedc534b4525d96f9235d15f6d) |

## beta · 保存群体统计量

[架构分支](https://github.com/strii0721/scp-fm/tree/arch/pop-fm/beta) · [源代码](src/nn/pop_fm/beta)

| 代表实验 | 这一步的改动 | 原名与原提交 | 合并提交 |
| --- | --- | --- | --- |
| EXP_005 | 指定要保存的均值、零表达比例等统计量，学习各基因在细胞中的表达排序。 | beta · [5b80596](https://github.com/strii0721/scp-fm/commit/5b805964c94e47b2df369448ea0b15940a9d81f0) | [b6e5f96](https://github.com/strii0721/scp-fm/commit/b6e5f962e0957c78ab66bcf741ae1665c8879355) |
| EXP_040 | 把细胞分组，在各组内分别记录表达分布与相关性。 | delta · [1dadf42](https://github.com/strii0721/scp-fm/commit/1dadf42b8c26d6d8b997dcdadc2954043f5ad30f) | [b6e5f96](https://github.com/strii0721/scp-fm/commit/b6e5f962e0957c78ab66bcf741ae1665c8879355) |
| EXP_090 | 用参考细胞的表达排序，把统计量还原成一批细胞。 | iota · [92b87d1](https://github.com/strii0721/scp-fm/commit/92b87d183c0b736a4cb1b6136ba56e6ec7a0c07c) | [2659dd6](https://github.com/strii0721/scp-fm/commit/2659dd6fbb9e322cbdbe8e041598f6e450e388a5) |
| EXP_094 | 补充多个表达方向共同变化的信息。 | lambda · [485a6c6](https://github.com/strii0721/scp-fm/commit/485a6c6f0482b9fb8c341761e2cb1ab7f8a927fa) | [2659dd6](https://github.com/strii0721/scp-fm/commit/2659dd6fbb9e322cbdbe8e041598f6e450e388a5) |
| EXP_096 | 扩展到全部基因，调整各细胞的总计数。 | mu · [1644d4a](https://github.com/strii0721/scp-fm/commit/1644d4a9990a2e3b5fa396ad2ab76bff76f39386) | [2659dd6](https://github.com/strii0721/scp-fm/commit/2659dd6fbb9e322cbdbe8e041598f6e450e388a5) |
| EXP_097 | 保留基因均值，用训练数据估计未保存的检出率和波动。 | nu · [857567e](https://github.com/strii0721/scp-fm/commit/857567e1d70361e699e4b932bbdb8e0e179add87) | [2659dd6](https://github.com/strii0721/scp-fm/commit/2659dd6fbb9e322cbdbe8e041598f6e450e388a5) |
| EXP_104 | 增加非线性特征，区分均值和协方差相同的群体。 | xi · [ad6a8f2](https://github.com/strii0721/scp-fm/commit/ad6a8f226660722a186104294f9ac64740078b56) | [5744538](https://github.com/strii0721/scp-fm/commit/5744538a890d8d7796bac42aad959ceb63f34921) |
| EXP_107 | 把基因分块，用少量投影保存均值变化。 | pi · [194c826](https://github.com/strii0721/scp-fm/commit/194c826ab98c9e48588ea8aac363bce6caf33ab3) | [5744538](https://github.com/strii0721/scp-fm/commit/5744538a890d8d7796bac42aad959ceb63f34921) |
| EXP_110 | 由噪声生成基因的表达排序，减少对真实参考细胞的依赖。 | rho · [b161113](https://github.com/strii0721/scp-fm/commit/b1611132be326e2c404b9d9e6f32a85f3820e4c6) | [5744538](https://github.com/strii0721/scp-fm/commit/5744538a890d8d7796bac42aad959ceb63f34921) |
| EXP_114 | 保存部分协方差，再估计省略的部分。 | sigma · [a9fc1e0](https://github.com/strii0721/scp-fm/commit/a9fc1e0b49099d0bebf0326658ec3f4d931c3c2f) | [5744538](https://github.com/strii0721/scp-fm/commit/5744538a890d8d7796bac42aad959ceb63f34921) |
| EXP_115 | 用直方图记录均值和方差以外的分布形状。 | tau · [45e6063](https://github.com/strii0721/scp-fm/commit/45e6063b89b24702c09508a9a1aba598b2dbe3fa) | [5744538](https://github.com/strii0721/scp-fm/commit/5744538a890d8d7796bac42aad959ceb63f34921) |
| EXP_121 | 在较少的坐标里保留少数基因的大幅变化。 | upsilon · [1e65e57](https://github.com/strii0721/scp-fm/commit/1e65e577665f00741ad3a513e94b46fd7bfc0c3b) | [5744538](https://github.com/strii0721/scp-fm/commit/5744538a890d8d7796bac42aad959ceb63f34921) |
| EXP_127 | 变换协方差和直方图的坐标，检验群体间的距离。 | phi · [47194ab](https://github.com/strii0721/scp-fm/commit/47194abe6767cd2680555c0ac7581e87559ca9b0) | [5744538](https://github.com/strii0721/scp-fm/commit/5744538a890d8d7796bac42aad959ceb63f34921) |
| EXP_131 | 分别记录不同细胞状态的占比和组内表达特征。 | chi · [5574c7f](https://github.com/strii0721/scp-fm/commit/5574c7fc9b18a11c504b43d9cc40ed7dc8f68e54) | [5744538](https://github.com/strii0721/scp-fm/commit/5744538a890d8d7796bac42aad959ceb63f34921) |
| EXP_140 | 在总维度固定时，根据还原误差分配各基因组的维度。 | psi · [ba97948](https://github.com/strii0721/scp-fm/commit/ba9794833bd614df8a8ffbb49f2736949d320a46) | [5744538](https://github.com/strii0721/scp-fm/commit/5744538a890d8d7796bac42aad959ceb63f34921) |
| EXP_152 | 压缩协方差和组内统计量，后续继续比较宽度、抽样方式和大幅变化的保留。 | omega · [362c7e8](https://github.com/strii0721/scp-fm/commit/362c7e836fafd3745c23c8eb40a48141135ef586) | [5744538](https://github.com/strii0721/scp-fm/commit/5744538a890d8d7796bac42aad959ceb63f34921) |

## gamma · 从矩阵中恢复细胞

[架构分支](https://github.com/strii0721/scp-fm/tree/arch/pop-fm/gamma) · [源代码](src/nn/pop_fm/gamma)

| 代表实验 | 这一步的改动 | 原名与原提交 | 合并提交 |
| --- | --- | --- | --- |
| EXP_048 | 从矩阵中恢复细胞投影。EXP_052 进一步恢复成对基因的表达组合。 | epsilon · [4eeb67b](https://github.com/strii0721/scp-fm/commit/4eeb67ba6373c96d1b33cc9ef111e9a37f1e11ed) | [8406d44](https://github.com/strii0721/scp-fm/commit/8406d442f72d566fa04071b17a9a5dc688b5508d) |
| EXP_085 | 沿用矩阵分解，直接求出连续表达值。 | zeta · [3edd5ca](https://github.com/strii0721/scp-fm/commit/3edd5ca3e74ff4ebbd786bc8ce7acd3a7bf49ee7) | [8406d44](https://github.com/strii0721/scp-fm/commit/8406d442f72d566fa04071b17a9a5dc688b5508d) |
| EXP_086 | 为每个细胞计算多个标记，减少分解时混淆细胞的情况。 | eta · [1ac97a0](https://github.com/strii0721/scp-fm/commit/1ac97a08c300848d081ffd6a1c363fc37c15e788) | [8406d44](https://github.com/strii0721/scp-fm/commit/8406d442f72d566fa04071b17a9a5dc688b5508d) |
| EXP_087 | 保留 EXP_086 的解码器，增加比较群体距离的特征。EXP_088 复核抽样，EXP_089 调整尺度。 | theta · [38889b0](https://github.com/strii0721/scp-fm/commit/38889b052ea1ec6b2c4f989287d7369c38cf5237) | [8406d44](https://github.com/strii0721/scp-fm/commit/8406d442f72d566fa04071b17a9a5dc688b5508d) |

## delta · 额外保存细胞分配（对照）

[架构分支](https://github.com/strii0721/scp-fm/tree/arch/pop-fm/delta) · [源代码](src/nn/pop_fm/delta)

| 代表实验 | 这一步的改动 | 原名与原提交 | 合并提交 |
| --- | --- | --- | --- |
| EXP_092 | 额外保存每个基因的计数分给了哪些细胞。 | kappa · [8818abf](https://github.com/strii0721/scp-fm/commit/8818abfc8a9d0c38924fee792fe7d35d2147405d) | [2659dd6](https://github.com/strii0721/scp-fm/commit/2659dd6fbb9e322cbdbe8e041598f6e450e388a5) |
| EXP_105 | 先估计分配，再保存差额和检出位置，测量额外信息的存储代价。 | omicron · [aaeaa8d](https://github.com/strii0721/scp-fm/commit/aaeaa8dfe229ac7c700331760b8442f6ba50a3a9) | [2659dd6](https://github.com/strii0721/scp-fm/commit/2659dd6fbb9e322cbdbe8e041598f6e450e388a5) |

## 复现旧实验

旧代码按上表的原提交或相应的实验分支检出。早期 gamma 和 delta 已经改名，复现时应核对提交号。原有的模型文件格式和日志键保留历史拼写。

例如，EXP_005 至 EXP_008 的训练入口保存在 `5b80596`。EXP_086 与 EXP_087 共用解码器，EXP_088 的还原结果只计一次。EXP_267 的联合预测代码仍在 `exp/scp-fm/267`，没有通过此次合并改写。
