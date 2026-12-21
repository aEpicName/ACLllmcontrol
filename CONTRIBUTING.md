# Contributing to ACLllmcontrol

感谢对本项目的关注！在提交代码或文档前，请遵循以下开发与质量规范。

## 1. 开发环境准备

```bash
pip install -r requirements.txt
```

如需运行在线 LLM / Vision 实验，请复制配置模板到本地根目录（该文件已被 `.gitignore` 严格排除，**严禁提交入库**）：

```bash
cp config/h4_user_config.example.json h4_user_config.json
```

## 2. 核心工程红线

1. **零真值泄露（Zero Ground-Truth Leakage）**：所有位姿、导航、避障、误差预算与 AR 投影必须完全依赖光学相机观测（`TARGET_FROM_TRUTH = 0`），严禁将 MuJoCo 场景真值回灌给决策或控制层。
2. **离线门控优先**：所有自动化测试必须保持 `DSH_R5_ALLOW_API=0`（零外网 API 调用）；在线请求默认不设置 `max_tokens`，避免推理模型截断。
3. **审计与重放兼容**：修改协议或归档字段后，必须确保 `h5_audit` 与 `h5_replay` 逐字节重放全部通过。
4. **隐私与密钥保护**：严禁在代码、测试、文档或提交信息中写入真实 API Key、个人手机号、邮箱或本机绝对路径。

## 3. 提交前必跑检查

```bash
# 全量静态编译 + 15 个离线自测套件（零外网）
python scripts/run_tests.py

# 推送前隐私与敏感信息体检
python src/governance/h4_run_manager.py privacy-check
```

## 4. Commit 与变更记录规范

- 推荐采用 Conventional Commits 风格：`feat(...)`、`fix(...)`、`docs(...)`、`refactor(...)`、`test(...)`、`chore(...)`。
- 重要功能与架构改动请同步更新根目录 [CHANGELOG.md](CHANGELOG.md)。
