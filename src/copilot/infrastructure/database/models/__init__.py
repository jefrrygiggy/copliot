from copilot.infrastructure.database.models.agent_approval import AgentApprovalRequestModel
from copilot.infrastructure.database.models.audit_log import AuditLogModel
from copilot.infrastructure.database.models.base import Base, TimestampMixin, UUIDMixin
from copilot.infrastructure.database.models.chat import ChatMessageModel, ChatSessionModel
from copilot.infrastructure.database.models.department import DepartmentModel
from copilot.infrastructure.database.models.document import (
    DocumentACLModel,
    DocumentChunkModel,
    DocumentModel,
    DocumentVersionModel,
    TenantCorpusVersionModel,
)
from copilot.infrastructure.database.models.evaluation import EvaluationDatasetModel, EvaluationRecordModel
from copilot.infrastructure.database.models.knowledge_gap import (
    KnowledgeGapModel,
    KnowledgeGapOccurrenceModel,
)
from copilot.infrastructure.database.models.outbox import OutboxModel, ProcessedEventModel
from copilot.infrastructure.database.models.permission import PermissionModel
from copilot.infrastructure.database.models.role import RoleModel
from copilot.infrastructure.database.models.system_setting import SystemSettingModel
from copilot.infrastructure.database.models.tool_approval import ToolApprovalModel
from copilot.infrastructure.database.models.user import UserModel

__all__ = [
    "AuditLogModel",
    "AgentApprovalRequestModel",
    "Base",
    "UUIDMixin",
    "TimestampMixin",
    "ChatMessageModel",
    "ChatSessionModel",
    "DepartmentModel",
    "DocumentACLModel",
    "DocumentChunkModel",
    "DocumentModel",
    "DocumentVersionModel",
    "TenantCorpusVersionModel",
    "EvaluationDatasetModel",
    "EvaluationRecordModel",
    "KnowledgeGapModel",
    "KnowledgeGapOccurrenceModel",
    "OutboxModel",
    "ProcessedEventModel",
    "PermissionModel",
    "RoleModel",
    "SystemSettingModel",
    "ToolApprovalModel",
    "UserModel",
]
