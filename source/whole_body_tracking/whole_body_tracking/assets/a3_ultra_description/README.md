# A3U 统一描述

刚性足以 `2026-10-26_12-33-56` 和 `2026-10-27_00-51-12` 两次训练的旧原始 USD
为基线。当前版本包含局部腕部避让修形，以及 2026-11-11 的分部件手部碰撞体。
被动足于 2026-11-11 按用户要求将骨盆、躯干主碰撞体对齐刚性足，并同步 URDF、USD 和 MJCF。
被动足关节、足部几何、质量惯量及任务配置保持不变；源 URDF 材质统一为灰色。

## 入口

- 刚性 USD：`rigid/usd/a3u_29dof.usd`，不需要 variant。
- 刚性 URDF：`rigid/urdf/a3u_29dof.urdf`，不需要配套 SRDF。
- 刚性 MJCF：`rigid/mjcf/a3u_29dof.xml`。
- 被动足 USD：`passive/usd/a3u_29dof_mjcf/a3u_29dof.usda`，选择 `Physics=mujoco`。
- 被动足 MJCF：`passive/mjcf/a3u_29dof.xml`。

刚性模型仍为 29 个主动关节、30 个刚体；两种物理版本不能直接互换世界模型 checkpoint。

## 手部碰撞体（2026-11-11）

左右 `L_hand_convex / R_hand_convex` 原先各用一个凸包包住整只张开的手，
将虎口和指间空隙也填成碰撞区域。现在每只手改为 9 个凸体：

- 手掌前后两段，局部重叠 4 mm，分割时保留原始视觉三角形的切面交点。
- 拇指根部、近端、末端三段。
- 其余四指各一段，保持指间空隙。

这些部件是同一个 yaw 刚体上的多个碰撞形状，没有增加手指自由度。
拟合读取原始 USD 的真实视觉网格；先拟合各解剖部件，预留 0.5 mm 拟合余量，
再与原手部凸包取交集，并限制每片最多 64 顶点。最终形状全部在旧凸包内部，
不会扩大原来的外部碰撞空间。yaw 壳体、相机和先前的 roll 修形完全不变。
全模型从 59 增至 75 个碰撞体（72 mesh、3 cylinder）。

按真实视觉三角形面积加权，每侧抽样 50,000 个点，再计算到新碰撞体并集的
欧氏距离：左/右直接覆盖 99.480% / 99.476%；在 0.5 mm 内均为 100%。
抽样最大未覆盖距离分别为 0.278 / 0.261 mm。
原手部碰撞并集体积保留约 48.16% / 44.03%；这是移除虎口、指间等多余包络后
的碰撞体积比例，不是外观覆盖率。虎口中心测试区域在新形状中的填充率为 0。
采样定义、种子和测试区域记录在 `metadata/hand_coverage.json` 及验证脚本中。

![手部修改前后对比](metadata/hand_comparison.png)

## 已保留的腕部修形

`wrist_roll_Link` 的四个原始碰撞网格已按 pitch/yaw 全限位扫掠作局部避让。
左侧两个网格分别用 4 / 4 个凸体表示，右侧用 4 / 3 个凸体表示，
每个原凸包的体积保留约 77.2%、74.9%、78.6%、72.9%。
本次手部修改没有再次修改这些 roll 几何，也没有新增碰撞排除或修改碰撞掩码。

![双腕 roll 局部修形](metadata/wrist_comparison_detail.png)

之前的腕部验收记录保存为 `metadata/wrist_validation_before_hand.json`。
其中完整腕部体积/表面覆盖数据针对修改手部之前的版本，不代表当前手部版本。
当前资产的哈希和验收结果见 `metadata/validation.json`。

## 保持不变的属性

不可变旧 USD：`rigid/source/a3u_29dof_legacy.usd`，SHA256：

```text
9ffeab3d0f68dce677b356d3279acfdc0d53250e247dab48f221c01a304424cf
```

生成器直接复制旧 USD，仅改变四个 roll 网格及两个手部网格的几何属性，
新子凸体继承原碰撞形状的物理属性。逐属性检查保证视觉网格、质量、质心、惯量、
足部几何、关节限位、驱动和过滤关系保持一致。新增形状不参与质量重算。
本次相对上一版的 USD 差异仅为两个手部网格与 16 个新增子凸体；
MJCF 的质量、质心、惯量、关节/驱动等数组也进行了逐项完全相等检查。

MJCF 和 URDF 从修改后的 USD 实际 Newton 模型导出，三种格式核对完整惯量张量、
FK、碰撞允许图及凸包形状。MJCF 没有显式 exclude。
URDF 写入完整惯量张量；MuJoCo 重新对角化有小的数值误差，回归容差为
2e-7 kg·m²，文件中的张量另作严格核对。

### 共享 STL 网格

刚性足 URDF 和 MJCF 共用 `rigid/meshes/` 下按部件命名的二进制 STL。
不再生成 `meshes/visual/`、`meshes/compiled/` 或单独的 OBJ 副本。
外观直接从旧 USD 的可见网格提取，碰撞网格从实际运行模型提取；外观仍关闭碰撞、
不参与质量计算。URDF 使用 MJCF 中写入的网格位姿，避免重复应用 MuJoCo 编译时的
网格中心／主轴变换。训练 USD 不变，被动足资产不变。

共 155 个共享 STL，约 49.72 MiB；此前两套 OBJ 及碰撞网格共约 99.59 MiB。
修改前后 MJCF 的碰撞及外观顶点在刚体坐标系中相同；URDF 最大顶点偏差小于 2 nm。
质量、惯量、质心、关节和接触参数逐数组相等。验证见 `metadata/rigid_shared_stl.json`。

## 被动足腰部修复（2026-11-11）

旧骨盆球体与躯干在腰部运动中相交；裸 URDF 的 17³ 全限位扫描有
2,036 / 4,913 个姿态出现穿透，最大 32.006 mm。旧 USD/MJCF 的 pelvis/torso
过滤关系遮蔽了该接触，MuJoCo 原生 URDF 导入则不会应用 URDF 内嵌的排除。

当前直接采用刚性足对应几何：骨盆为半径 55 mm、长度 100 mm 的横向圆柱，
中心位于 pelvis_link 坐标系 `(0, 0, -175 mm)`；躯干主碰撞体采用刚性足凸包。
仅替换这两个碰撞体，并移除它们之间已无必要的排除关系。没有增加排除。
USD 在顶层覆盖几何，三个 Physics variant 均生效；payload、其他碰撞体及
质量、惯量、质心、关节限位、驱动、弹簧、阻尼完全不变。
旧 USD 碰撞体路径仍含 `pelvis_sparse_contained_sphere`，实际类型已为 Cylinder；
保留路径是为了保持现有 variant 的物理属性绑定。

相对修复前版本，75 个原文件字节不变，修改 URDF、MJCF、USD 顶层共 3 个文件，
新增 `passive/meshes/torso_rigid_waist.obj`。当前 79 文件清单与哈希记录于
`metadata/passive_current_files.json`，验证器直接核对当前版本。
`metadata/passive_files.json` 和 `metadata/passive_urdf_display.json` 保留为历史基线与颜色变更记录。

三种格式及原生 URDF 分别扫描 41³ 网格加 10,000 个随机腰部姿态，共 78,921 个，
均未发现 pelvis/torso 穿透。原生 URDF 另作 17³ 全碰撞对扫描，也没有穿透
（其他关节保持默认姿态）。23 项回归测试及 GPU 2 环境、2,000 物理步测试通过。
这是加载与有限数值检查，不是训练后策略站立验收；有限扫描不构成连续全空间证明。
详细记录见 `metadata/passive_waist_validation.json`。

![被动足腰部修改前后](metadata/passive_waist_comparison.png)

碰撞模型变化导致资产指纹改变，旧 checkpoint 的严格资产恢复校验可能拒绝加载。
未把此次物理改动伪装为旧资产兼容别名。

## 使用 MuJoCo 官方查看器

被动足原始 URDF 的材质颜色已经统一为灰色；直接使用官方命令：

```bash
conda activate gmt_newton
python -m mujoco.viewer --mjcf=source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_description/passive/urdf/model.urdf
```

打开后按空格暂停、点击 Simulation → Reset，展开右侧 Joint 调整关节，单位为弧度。
被动足 URDF 的碰撞体在 group 0，外观在 group 1；按 `1` 隐藏外观即可查看碰撞体。
C 显示接触记录，F 显示接触力，F1 打开官方帮助。

URDF 的 collision 没有标准材质字段；MuJoCo 沿用 link 的 visual 材质颜色。
因此修改的是原 URDF 的 43 处材质颜色，66 个碰撞体均为灰色，外观颜色也一并变灰。
颜色变更本身不改变物理参数；后续腰部几何修复与 USD/MJCF 同步见上节。
原自定义查看器及专属测试已删除。

刚性足使用同步后的 MJCF，碰撞体在 group 3，外观在 group 1：

```bash
python -m mujoco.viewer --mjcf=source/whole_body_tracking/whole_body_tracking/assets/a3_ultra_description/rigid/mjcf/a3u_29dof.xml
```

按 `3` 显示碰撞体、`1` 隐藏外观。官方界面默认会推进物理，检查静态姿态时先暂停并复位。

## 生成与验证

在 GMT 根目录、现有 gmt_newton 环境运行：

```bash
# 根据已验收配方重建三种格式。
python scripts/build_a3u_rigid_asset.py
# 将被动足的两个腰部碰撞体同步为当前刚性足几何；不重建其他部位。
python scripts/sync_a3u_passive_waist.py
python scripts/validate_a3u_asset.py
OPENBLAS_NUM_THREADS=1 python scripts/validate_a3u_hand_collision.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=source/whole_body_tracking \
  python -m pytest -q tests/test_a3u_rigid_asset.py tests/test_a3u_collision_parity.py \
  tests/test_a3u_asset_consumers.py tests/test_a3u_passive_tasks.py \
  tests/test_supermimic_depth_camera.py tests/test_a3u_passive_waist.py

# 需要重新拟合手部时；之后须重建、重新运行限位和覆盖验收。
OPENBLAS_NUM_THREADS=1 python scripts/fit_a3u_hand_collision.py
```

两份配方 `rigid/source/{wrist_clearance,hand_collision}.json` 都绑定旧 USD 的 SHA256。
腕部的原始拟合入口为 `scripts/fit_a3u_wrist_collision.py`，采用 101×101 pitch/yaw
网格及 1 mm 分离余量；本次没有重拟合腕部。所有资源均位于 GMT 内。

## 验收结果与边界

- 33 项资产/任务回归、68 个子测试通过；原生 MuJoCo 键盘和滑条另作桌面实测。
- 每格式、每腕 201×201 网格加 10,000 个随机姿态，共 50,401 个姿态，
  目标 roll/yaw 对超过 1 μm 的穿透为 0。
- MJCF、USD 各追加原始 CCD/gap 参数的每腕 20,201 姿态复核，无目标穿透。
- 每格式 6,241 个常见动作/全限位姿态，腰、踝和目标 roll/yaw 对均无目标穿透。
- 当前 USD 完成 IsaacLab/Newton GPU 2 环境、2,000 个 1 ms 物理步的加载与
  有限数值冒烟测试。固定 PD 会前倾，不作为策略站立验收。

高精度 CPU 几何诊断关闭 midphase，绕过已知 Newton CPU BVH 缓存问题，并在
诊断内存中设 gap=0；原始 CCD/gap 的扫描另行运行。生产后端参数没有改变。
有限扫描和随机表面采样不等于任意连续姿态或所有表面的完全证明。
极端折腕仍可能出现真实手部/前臂接触，未通过过滤禁用这些接触。

## 原生 MJCF 的 gap 修正（2026-11-11）

导出用 Newton builder 默认 `rigid_gap=0.1 m` 曾被复制进刚性 MJCF 的 75 个碰撞体，
导致零位产生 1,563 条未激活的近距离记录，开启 C 后出现大量青蓝色标记。
现将导出 builder 的默认 gap 显式设为 0，再重新生成 MJCF；75 处 gap 均为 0。
这是导出默认值修正，不向 USD 写入属性，也不改变训练 builder 的配置。

逐 XML 属性对比确认本次刚性 MJCF 只有 gap 改变。刚性 USD、URDF 内容未变；
该次 gap 修复未改被动足；随后用户授权仅修改源 URDF 的材质颜色。零位接触记录为 0，三格式碰撞几何/关节扫描、真实碰撞
存在性和灰色显示的物理参数不变检查通过：16 项测试、68 个子测试。
验证记录位于 `tmp/a3u_gap_fix/`。
