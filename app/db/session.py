# Generator 是生成器类型注解，说明这个函数用 yield
from collections.abc import Generator

# sqlalchemy核心：create_engine 创建数据库引擎；Session 会话工厂
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

# 读取配置（数据库连接串 database_url 放在配置文件里，不和代码硬写死）
from app.config import get_settings

# 加载配置对象，里面包含 postgres 的连接地址，类似 postgresql://user:pass@127.0.0.1:5432/dbname
settings = get_settings()

# ========== 1. 创建数据库引擎 engine【重点1】==========
# engine = create_engine(
#     settings.database_url,
#     pool_pre_ping=True,  # ✅ 重点！连接池探活
# )
engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    connect_args={"connect_timeout": 5},
)

# ========== 2. 制造会话工厂 SessionLocal【重点2】==========
SessionLocal = sessionmaker(
    bind=engine,  # 绑定到上面的数据库引擎
    class_=Session,  # 使用sqlalchemy的Session类
    autoflush=False,  # ✅ 重点：关闭自动flush
    expire_on_commit=False,  # ✅ 重点：提交后不自动让对象过期
)


# ========== 3. 依赖函数 get_db()【核心重点，面试高频】==========
def get_db() -> Generator[Session, None, None]:
    # 新建一个数据库会话（相当于拿到一个数据库连接）
    db = SessionLocal()
    try:
        # yield：把db会话交给FastAPI接口使用
        yield db
    finally:
        # 不管接口正常跑完、还是代码抛异常报错，一定会执行 finally，关闭会话
        db.close()
