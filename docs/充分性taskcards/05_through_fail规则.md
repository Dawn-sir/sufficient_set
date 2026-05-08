# ReX-mmrotate 充分性分支 through / fail 规则

## 1. 规则定位

本文件只定义一件事：

> 对某个 mutant 图像，原目标实例是否仍然“成立”。

这个判断是 ReX 检测版中的核心二值条件。  
所有 passing / failing mutant、责任累计和最终 sufficient set 都依赖它。

---

## 2. 输入

输入包括：
- 原目标 `Target`
- 当前 mutant 的全部检测结果
- 配置阈值 `tau_iou`, `tau_conf`
- 可选中心距离阈值 `tau_center`

---

## 3. 匹配规则

### Step 1：同类别筛选
只保留与 `target.class_id` 相同的候选框。

若无同类别候选，直接判 fail。

### Step 2：按 rIoU 选最佳匹配
在同类别候选中，选与原目标旋转框 rIoU 最大的那个。

### Step 3：可选中心门控
若启用中心门控，则要求候选框中心点与原目标中心点距离不超过阈值。

### Step 4：歧义处理
若存在两个或多个候选框：
- rIoU 很接近
- 且中心距离都满足阈值

则标记为 `ambiguous`。  
V1 中对 ambiguous mutant 建议不计入 through，也不计入 fail，直接丢弃。

---

## 4. through 判定

V1 规则固定为：

> through = 类别一致 ∧ rIoU >= tau_iou ∧ conf >= tau_conf

若任一条件不满足，则 fail。

---

## 5. 推荐阈值使用方式

### tau_iou
用于约束定位质量，防止“附近另一个同类目标顶上来”。

### tau_conf
用于约束检测质量，防止“虽然框还在，但分数已低到不可信”。

### tau_center
仅用于近邻同类目标场景下的辅助门控。V1 可以先做开关式配置。

---

## 6. 设计理由

### 为什么不能只看 conf
因为高分框不一定是原目标实例。

### 为什么不能只看 IoU
因为框可能位置接近，但类别已变，或者低分不可信。

### 为什么要同类别优先
因为检测解释是实例级，不应让别的类别框替代原目标。

---

## 7. 当前版本边界

V1 不做：
- 软 through 分数
- 类别相似度连续版本
- 更复杂的实例关联图

V1 只做：
- 硬 through / fail 判定
- 实例级匹配
- 近邻同类的简单歧义抑制

---

## 8. 后续可升级方向

### V1.1
加入中心门控和 ambiguous mutant 过滤。

### V1.2
同时保留一个连续 target-aware score，用于分析，但不替代 through / fail。

### V2
把 through / fail 从硬阈值扩展为“通过概率”或“软保持度”。
