"""
Role-Based Access Control (RBAC) for enterprise document access.
Simulates enterprise access patterns with student, staff, and admin roles.
"""

from enum import Enum
from functools import wraps
from typing import Callable, Optional, Set

from pydantic import BaseModel, Field


class Permission(str, Enum):
    """Available permissions in the system."""

    # Document permissions
    READ_PUBLIC = "read:public"
    READ_INTERNAL = "read:internal"
    READ_CONFIDENTIAL = "read:confidential"
    WRITE_DOCUMENTS = "write:documents"
    DELETE_DOCUMENTS = "delete:documents"

    # Query permissions
    QUERY_BASIC = "query:basic"
    QUERY_ADVANCED = "query:advanced"
    QUERY_UNRESTRICTED = "query:unrestricted"

    # Admin permissions
    VIEW_AUDIT_LOGS = "view:audit_logs"
    MANAGE_USERS = "manage:users"
    MANAGE_ROLES = "manage:roles"
    SYSTEM_CONFIG = "system:config"

    # Agent permissions
    USE_RETRIEVAL_AGENT = "agent:retrieval"
    USE_VALIDATION_AGENT = "agent:validation"
    USE_ALL_AGENTS = "agent:all"


class Role(str, Enum):
    """Available roles in the system."""

    STUDENT = "student"
    STAFF = "staff"
    ADMIN = "admin"


# Role-to-Permission mapping
ROLE_PERMISSIONS: dict[Role, Set[Permission]] = {
    Role.STUDENT: {
        Permission.READ_PUBLIC,
        Permission.QUERY_BASIC,
        Permission.USE_RETRIEVAL_AGENT,
    },
    Role.STAFF: {
        Permission.READ_PUBLIC,
        Permission.READ_INTERNAL,
        Permission.QUERY_BASIC,
        Permission.QUERY_ADVANCED,
        Permission.WRITE_DOCUMENTS,
        Permission.USE_RETRIEVAL_AGENT,
        Permission.USE_VALIDATION_AGENT,
    },
    Role.ADMIN: {
        Permission.READ_PUBLIC,
        Permission.READ_INTERNAL,
        Permission.READ_CONFIDENTIAL,
        Permission.WRITE_DOCUMENTS,
        Permission.DELETE_DOCUMENTS,
        Permission.QUERY_BASIC,
        Permission.QUERY_ADVANCED,
        Permission.QUERY_UNRESTRICTED,
        Permission.VIEW_AUDIT_LOGS,
        Permission.MANAGE_USERS,
        Permission.MANAGE_ROLES,
        Permission.SYSTEM_CONFIG,
        Permission.USE_RETRIEVAL_AGENT,
        Permission.USE_VALIDATION_AGENT,
        Permission.USE_ALL_AGENTS,
    },
}


class User(BaseModel):
    """User model with role-based access."""

    id: str = Field(..., description="Unique user identifier")
    username: str = Field(..., description="User's display name")
    email: Optional[str] = Field(default=None, description="User's email")
    role: Role = Field(default=Role.STUDENT, description="User's role")
    department: Optional[str] = Field(default=None, description="User's department")
    active: bool = Field(default=True, description="Whether user is active")
    metadata: dict = Field(default_factory=dict, description="Additional metadata")

    @property
    def permissions(self) -> Set[Permission]:
        """Get all permissions for this user's role."""
        return ROLE_PERMISSIONS.get(self.role, set())

    def has_permission(self, permission: Permission) -> bool:
        """Check if user has a specific permission."""
        return permission in self.permissions

    def can_read_document(self, classification: str) -> bool:
        """Check if user can read a document based on its classification."""
        classification_map = {
            "public": Permission.READ_PUBLIC,
            "internal": Permission.READ_INTERNAL,
            "confidential": Permission.READ_CONFIDENTIAL,
        }
        required_permission = classification_map.get(
            classification.lower(), Permission.READ_CONFIDENTIAL
        )
        return self.has_permission(required_permission)


class RoleManager:
    """
    Manages role-based access control operations.

    In production, this would integrate with an identity provider
    (LDAP, OAuth, SAML, etc.). This implementation simulates
    enterprise RBAC patterns for demonstration.
    """

    def __init__(self):
        # Simulated user database
        self._users: dict[str, User] = {}
        self._setup_demo_users()

    def _setup_demo_users(self) -> None:
        """Set up demonstration users for each role."""
        demo_users = [
            User(
                id="student_001",
                username="alice_student",
                email="alice@university.edu",
                role=Role.STUDENT,
                department="Computer Science",
            ),
            User(
                id="staff_001",
                username="bob_staff",
                email="bob@university.edu",
                role=Role.STAFF,
                department="IT Services",
            ),
            User(
                id="admin_001",
                username="carol_admin",
                email="carol@university.edu",
                role=Role.ADMIN,
                department="Administration",
            ),
        ]
        for user in demo_users:
            self._users[user.id] = user

    def get_user(self, user_id: str) -> Optional[User]:
        """Get user by ID."""
        return self._users.get(user_id)

    def get_user_by_username(self, username: str) -> Optional[User]:
        """Get user by username."""
        for user in self._users.values():
            if user.username == username:
                return user
        return None

    def create_user(
        self,
        user_id: str,
        username: str,
        role: Role = Role.STUDENT,
        **kwargs,
    ) -> User:
        """Create a new user."""
        user = User(id=user_id, username=username, role=role, **kwargs)
        self._users[user_id] = user
        return user

    def update_role(self, user_id: str, new_role: Role) -> Optional[User]:
        """Update a user's role."""
        user = self._users.get(user_id)
        if user:
            user.role = new_role
            self._users[user_id] = user
        return user

    def check_permission(self, user_id: str, permission: Permission) -> bool:
        """Check if a user has a specific permission."""
        user = self.get_user(user_id)
        if not user or not user.active:
            return False
        return user.has_permission(permission)

    def get_accessible_classifications(self, user_id: str) -> list[str]:
        """Get list of document classifications user can access."""
        user = self.get_user(user_id)
        if not user:
            return []

        classifications = []
        if user.has_permission(Permission.READ_PUBLIC):
            classifications.append("public")
        if user.has_permission(Permission.READ_INTERNAL):
            classifications.append("internal")
        if user.has_permission(Permission.READ_CONFIDENTIAL):
            classifications.append("confidential")

        return classifications

    def list_users(self) -> list[User]:
        """List all users."""
        return list(self._users.values())

    def get_users_by_role(self, role: Role) -> list[User]:
        """Get all users with a specific role."""
        return [u for u in self._users.values() if u.role == role]


def require_permission(permission: Permission):
    """
    Decorator to enforce permission requirements on functions.

    Usage:
        @require_permission(Permission.READ_CONFIDENTIAL)
        def access_confidential_docs(user: User, ...):
            ...
    """

    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Look for user in args or kwargs
            user = kwargs.get("user")
            if user is None:
                for arg in args:
                    if isinstance(arg, User):
                        user = arg
                        break

            if user is None:
                raise PermissionError("No user context provided")

            if not user.has_permission(permission):
                raise PermissionError(
                    f"User {user.username} lacks permission: {permission.value}"
                )

            return func(*args, **kwargs)

        return wrapper

    return decorator


class DocumentAccessFilter:
    """
    Filters documents based on user permissions.
    Applied during retrieval to ensure users only see authorized content.
    """

    def __init__(self, role_manager: RoleManager):
        self.role_manager = role_manager

    def filter_documents(
        self,
        user_id: str,
        documents: list[dict],
    ) -> list[dict]:
        """
        Filter documents based on user's access level.

        Args:
            user_id: The user's ID
            documents: List of documents with 'classification' metadata

        Returns:
            Filtered list of documents the user can access
        """
        user = self.role_manager.get_user(user_id)
        if not user:
            return []

        accessible = self.role_manager.get_accessible_classifications(user_id)

        return [
            doc
            for doc in documents
            if doc.get("metadata", {}).get("classification", "public").lower()
            in accessible
        ]

    def get_retrieval_filter(self, user_id: str) -> dict:
        """
        Get a filter dict for vector store queries.
        Useful for filtering at the database level for efficiency.
        """
        accessible = self.role_manager.get_accessible_classifications(user_id)
        return {"classification": {"$in": accessible}}
