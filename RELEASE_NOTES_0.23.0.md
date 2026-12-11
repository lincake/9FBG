# 9FBG 0.23.0 源码开发版

## TSMixer 六轴力预测实验

- 新增中文训练方法“TSMixer（六轴力预测实验）”。按 TSMixer 的残差块结构，在时间维和变量维分别进行 MLP 混合；输入为连续真实 512 点光谱变化量与同步 PX6D 历史力，预测未来六轴力，并以独立识别头预测当前历史窗对应的点位/无接触类别。
- 可配置历史窗口、预测步长、混合层宽度、混合层数和 Dropout。服务端校验参数范围，仍按完整连续试次构造因果窗口，拒绝源帧中断；保持 A/B 来源与训练/验证分组，不使用 C 批数据。
- 模型保存至独立 `userdata/tsmixer_models/`，采用 `T` 前缀及独立清单/权重哈希，可在模型管理中列出、载入、回收和恢复。TimeXer 的 `X` 模型与既有 MLP＋GRU 模型格式不变。
- 实时预测须手动确认无载并建立本次参考；未来力结果只作研究观察，不代表当前力测量或硬件精度验收，`formal_ready=false`。不自动安装依赖、训练模型或连接设备。
- 模型结构参考 [Time-Series-Library TSMixer](https://github.com/thuml/Time-Series-Library/blob/main/models/TSMixer.py)，项目按 MIT License 发布；此适配保留 THUML / Tsinghua 来源归属，未复制数据集或上游 checkpoint。

## 验证状态

- TSMixer 前向形状/梯度与输入校验：2 项通过。
- 桌面工作区、HTTP 训练参数、偏好持久化、模型清单/回收恢复及既有 TimeXer 预测回归：50 项通过。
- 未训练真实会话模型或载入新权重，未连接硬件；未进行实机预测或精度验收。
