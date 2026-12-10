# 轻量版 Python3.13，比完整版小很多，适合打包
FROM python:3.13-slim


# - `PYTHONDONTWRITEBYTECODE=1`：不让 Python 生成 `.pyc` 缓存文件，减小镜像体积
# - `PYTHONUNBUFFERED=1`：日志不缓存，print 直接输出，看容器日志的时候实时打印（调试必备）
# - `PIP_NO_CACHE_DIR=1`：pip 安装包**不存缓存**，避免镜像变大
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DEFAULT_TIMEOUT=120
ENV PIP_RETRIES=10

WORKDIR /app

COPY requirements.txt .

ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn

RUN python -m pip install \
    --no-cache-dir \
    --index-url "$PIP_INDEX_URL" \
    --trusted-host "$PIP_TRUSTED_HOST" \
    -r requirements.txt


# 设定容器里的工作目录，后面所有 COPY、RUN 默认都在 `/app` 下面，相当于 cd 到 /app
WORKDIR /app

# 把你本机当前目录的 `requirements.txt` 复制到容器里的 `/app/requirements.txt`
COPY requirements.txt .

RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

# 【放进容器】：不是让容器自己新建文件，是把你电脑上这些文件 / 文件夹，复制一份放进容器里面。
# 数据库迁移（alembic）
COPY alembic.ini .
COPY migrations ./migrations  
COPY app ./app
COPY frontend ./frontend
COPY scripts ./scripts
COPY evaluation ./evaluation
COPY data ./data



#`useradd`：新建一个普通用户 `appuser`，UID=10001
#`chown -R`：把 `/app` 整个目录的所有权交给这个用户
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app


# 切换成刚才新建的 appuser，后面程序、CMD 都用这个普通用户运行
USER appuser


# 只是**声明**容器打算开放这两个端口，不是自动打开端口！
#8000：uvicorn 后端接口
#8501：一般是 Streamlit（你有 frontend 大概率是 streamlit）
#真正映射端口要在 `docker run -p` 里写
EXPOSE 8000
EXPOSE 8501



# - 容器启动时**默认执行的命令**
# - `uvicorn app.main:app`：运行 FastAPI，入口是 app 文件夹里 main.py 的 app 实例
# - `--host 0.0.0.0`：**重点！不能写 127.0.0.1**，0.0.0.0 代表允许外部（宿主机、别的容器）访问
# - 端口 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
