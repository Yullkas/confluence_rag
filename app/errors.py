class ChatError(Exception):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


class DependencyError(ChatError):
    pass


class DependencyUnavailable(DependencyError):
    pass


class DependencyTimeout(DependencyError):
    pass


class LoadRejected(ChatError):
    def __init__(self, code: str, retry_after: int):
        super().__init__(code)
        self.retry_after = retry_after


class ChatNotFound(ChatError):
    def __init__(self):
        super().__init__("chat_not_found")


class ChatConflict(ChatError):
    pass
