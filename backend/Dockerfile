FROM node:22-alpine
ENV NODE_ENV=production
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --omit=dev
COPY src ./src
COPY scripts ./scripts
USER node
EXPOSE 4000
# Same image runs the API (default) or the worker:  docker run ... node src/worker.js
CMD ["node", "src/server.js"]
