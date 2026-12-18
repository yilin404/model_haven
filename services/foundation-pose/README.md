# FoundationPose 位姿精修服务

已知已定标的带纹理 CAD 和相机系初值时，对一张 RGB-D 图中的多个物体执行 Refine。每件一个初值，默认迭代两次。服务不做检测、注册、候选评分或尺度优化。

## 启动

从 Model Haven 的 services/foundation-pose 目录执行。需要可用的 NVIDIA GPU、与 PyTorch cu128 匹配的 CUDA 编译工具链、Git 和 uv。使用已有的 FoundationPose 代码目录，其中应包含下面两个文件。

```text
weights/2023-10-28-18-33-37/
├── config.yml
└── model_best.pth
```

```bash
export FOUNDATIONPOSE_ROOT=/absolute/path/to/FoundationPose
bash setup.bash
uv run -- python main.py --host 127.0.0.1 --port 8011
```

安装与运行时使用同一个绝对路径。未设置时默认读取 Model Haven 根目录下的 deps/FoundationPose。安装脚本只检查现有代码与精修权重，依赖在本服务 .venv 内安装。uv.lock 只记录服务项目，CUDA 依赖由 setup.bash 管理。

GET /health 检查状态，首次有效请求懒加载模型，POST /unload 释放模型。共享基类负责串行推理和空闲卸载。建议单进程启动，使用受信任的本机输入。

## POST /refine

每场一次 application/json 请求。服务定义 RefineRequest 和 RefineResponse，数值数组复用 services/serialization.py 中的 NDArrayData。数组均携带 data、shape、dtype，data 是按 C 顺序排列的原始字节的 Base64 字符串。相机系为 OpenCV 约定，X 向右、Y 向下、Z 向前。

| 请求字段 | JSON 表示 | 含义 |
|---|---|---|
| image | 字符串 | PNG 或 JPEG 文件的 Base64，兼容图片数据 URL |
| depth | NDArrayData | float32，形状 (H, W)，米制相机 Z，0 表示缺失，尺寸与图片一致 |
| intrinsics | NDArrayData | float32 或 float64，形状 (3, 3)，无斜切针孔相机内参 |
| glb_data | UID 到字符串 | 以米为单位的自包含 GLB 的 Base64，保留资产根坐标系、纹理与节点变换 |
| initial_poses | UID 到 NDArrayData | float32 或 float64，形状 (4, 4)，资产根到相机的刚体变换 |
| iterations | 整数 | 默认 2，范围 1 到 10 |

构造 `RefineRequest` 时，字段校验器将图片解码为 RGB 的 PIL 图像，将深度、相机内参和初始位姿解码为 NumPy 数组，将每个 GLB 解码为文件字节。单件 GLB 的 Base64 解码失败时，内部以 `None` 标记，客户端仍须提交字符串。模型校验器检查图像尺寸和 UID 集合。推理线程逐件加载网格，保留纹理和节点变换。

glb_data 和 initial_poses 两个 UID 映射必须具有相同的非空键集合，顺序可以不同。每个资产只上传一次。调用方须在导出 GLB 时以原始资产根为中心一次性应用尺度，包括各节点的平移。服务按 `p_camera = R @ p_metric + t` 变换米制顶点。4×4 位姿只包含旋转和米制平移，请勿预先中心化资产或额外传递尺度。关节资产先按选定关节状态导出根坐标系下的完整 GLB。

成功响应包含 status、poses 和 failed_uids。poses 按 UID 返回经精修并恢复原始资产根节点的 4×4 相机系矩阵，使用 NDArrayData 编码。服务不改变尺度。调用方应同时检查 poses 和 failed_uids，全部物体失败时 poses 允许为空。单件 GLB 的 Base64 非法、模型几何损坏或预测非有限时记录对应 UID。请求校验失败返回 422，错误详情仅含 loc、msg、type，模型加载失败返回 503，推理异常返回 500。

## 示例客户端

在同一目录下放置 rgb.png、depth.npy、每件已定标资产的 UID.glb 和 metadata.json。下面是本地 metadata.json 的示例，客户端从文件构建最终 JSON 请求。

```json
{
  "intrinsics": [[600, 0, 320], [0, 600, 240], [0, 0, 1]],
  "iterations": 2,
  "objects": [{
    "uid": "mug_0",
    "pose": [[1, 0, 0, 0.1], [0, 1, 0, 0], [0, 0, 1, 1.3], [0, 0, 0, 1]]
  }]
}
```

```bash
uv run -- python example_client.py /path/to/scene
curl -X POST http://127.0.0.1:8011/unload
```

客户端使用 requests.post 的 json 参数。打印时将响应中的 poses 逐件还原为便于阅读的矩阵。
