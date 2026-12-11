# 9FBG 0.22.8

## TimeXer 帧数设置修复

- 将历史输入窗口 `context_length` 与未来预测步长 `prediction_length` 改为整数输入控件，保持 16–512 帧与 1–128 帧的既有范围。
- 修复保存 TimeXer 设置时整数校验拒绝控件产生的浮点值、导致操作失败的问题。
- 本次为源码开发版本；未训练模型、未连接硬件，未执行正式发布验收。

## 验证

- Qt 工作区与偏好测试：77 项通过。
- TimeXer 测试仍有一项 PyTorch 梯度断言失败；完整测试集运行时 PyTorch DLL 加载触发 Windows access violation，详见交付记录。
