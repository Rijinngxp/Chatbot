from . import auth, chat, documents, memory, system, tools

routers = [system.router, auth.router, chat.router, documents.router, memory.router, tools.router]
