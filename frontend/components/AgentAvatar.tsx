import { AGENT_BY_ID, type AgentId } from "@/lib/agents";
import type { AgentStatus } from "@/lib/warroom";
import { Icon } from "./Icon";

export function AgentAvatar({ id, status = "idle", size = 40 }: { id: AgentId | "system"; status?: AgentStatus; size?: number }) {
  if (id === "system") {
    return (
      <span className="avatar avatar-system" style={{ width: size, height: size }}>
        <Icon name="bolt" size={size * 0.5} />
      </span>
    );
  }
  const a = AGENT_BY_ID[id];
  return (
    <span
      className={`avatar avatar-${status}`}
      style={{ width: size, height: size, ["--c" as string]: a.color }}
      title={`${a.name}: ${a.role}`}
    >
      <Icon name={a.icon} size={Math.round(size * 0.5)} />
    </span>
  );
}
