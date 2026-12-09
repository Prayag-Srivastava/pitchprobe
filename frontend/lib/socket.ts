import { io, type Socket } from "socket.io-client";
import { API_URL, getToken } from "./api";

let socket: Socket | null = null;

export function getSocket(): Socket {
  if (!socket) {
    socket = io(API_URL, { auth: (cb) => cb({ token: getToken() }), transports: ["websocket", "polling"] });
  }
  return socket;
}
