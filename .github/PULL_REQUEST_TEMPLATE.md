name: Pull Request

description: 提交 Pull Request

body:
  - type: markdown
    attributes:
      value: |
        ## 变更说明
  - type: textarea
    id: summary
    attributes:
      label: 概述
      description: 这个 PR 做了什么？请用一两句话总结
      placeholder: |
        - 新增了 xxx 功能
        - 修复了 xxx Bug
        - 重构了 xxx 模块
    validations:
      required: true
  - type: markdown
    attributes:
      value: |
        ## 关联 Issue
  - type: input
    id: issue
    attributes:
      label: 关联的 Issue 编号
      placeholder: "Closes #123"
  - type: markdown
    attributes:
      value: |
        ## 类型
  - type: dropdown
    id: type
    attributes:
      label: 变更类型
      multiple: true
      options:
        - Bug fix（修复 Bug）
        - Feature（新功能）
        - Refactoring（重构）
        - Documentation（文档）
        - Style（格式化）
        - Performance（性能优化）
        - Test（测试）
        - Build / CI
        - Other
    validations:
      required: true
  - type: markdown
    attributes:
      value: |
        ## 自检清单
  - type: checkboxes
    id: checks
    attributes:
      label: 已检查？
      options:
        - label: 代码遵循项目现有的风格
        - label: 已添加/更新相关测试
        - label: 已通过本地测试（`python3 -m unittest discover -s tests -v`）
        - label: 已更新相关文档
        - label: 没有硬编码密钥或敏感信息
    validations:
      required: true
