// README: LOCAL OFFLINE USE ONLY. Run only on a self-hosted dedicated server started with
// -insecure and sv_lan 1. NEVER connect this to Valve matchmaking or community VAC servers.
//
// API verification (primary source: github.com/roflmuffin/CounterStrikeSharp, main):
//  - OnTick: Listeners.g.cs "OnTick" delegate, global, once per server tick  [VERIFIED]. No per-player/usercmd
//    hook found in the API [UNVERIFIED that none exists]; we loop players inside OnTick.
//  - Teleport(Vector?, QAngle?, Vector?): Core/Model/CBaseEntity.cs  [VERIFIED]
//  - Buttons: CPlayer_MovementServices.Buttons.ButtonStates (Generated/Schema)  [VERIFIED field; effect on bots UNVERIFIED]
//  - Events player_death/player_hurt/bomb_planted/bomb_exploded: Generated/GameEvents  [VERIFIED]
//  - Sockets: plain System.Net.Sockets (any .NET plugin)  [standard .NET]
using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using CounterStrikeSharp.API;
using CounterStrikeSharp.API.Core;
using CounterStrikeSharp.API.Modules.Utils;

public class Cs2Bridge : BasePlugin
{
    public override string ModuleName => "Cs2Bridge";
    public override string ModuleVersion => "0.1";
    readonly UdpClient tx = new();
    readonly IPEndPoint engine = new(IPAddress.Loopback, 27999);
    readonly ConcurrentQueue<JsonElement> cmds = new();
    readonly List<string> events = new();
    int tick;

    public override void Load(bool hotReload)
    {
        var rx = new UdpClient(new IPEndPoint(IPAddress.Loopback, 27998));
        new Thread(() => { // shortcut: no shutdown handling, fine for a dev plugin
            var ep = new IPEndPoint(IPAddress.Any, 0);
            while (true)
                try { foreach (var l in Encoding.UTF8.GetString(rx.Receive(ref ep)).Split('\n', StringSplitOptions.RemoveEmptyEntries)) cmds.Enqueue(JsonDocument.Parse(l).RootElement.Clone()); }
                catch { }
        }) { IsBackground = true }.Start();

        RegisterEventHandler<EventPlayerDeath>((e, _) => { lock (events) events.Add($"{{\"t\":\"kill\",\"victim\":{e.Userid?.Slot ?? -1},\"attacker\":{e.Attacker?.Slot ?? -1}}}"); return HookResult.Continue; });
        RegisterEventHandler<EventPlayerHurt>((e, _) => { lock (events) events.Add($"{{\"t\":\"hurt\",\"victim\":{e.Userid?.Slot ?? -1},\"attacker\":{e.Attacker?.Slot ?? -1},\"dmg\":{e.DmgHealth}}}"); return HookResult.Continue; });
        RegisterEventHandler<EventBombPlanted>((e, _) => { lock (events) events.Add($"{{\"t\":\"planted\",\"site\":{e.Site}}}"); return HookResult.Continue; });
        RegisterEventHandler<EventBombExploded>((e, _) => { lock (events) events.Add("{\"t\":\"exploded\"}"); return HookResult.Continue; });
        RegisterListener<Listeners.OnTick>(OnTick);
    }

    static string F(float v) => v.ToString("0.##", System.Globalization.CultureInfo.InvariantCulture);

    void OnTick()
    {
        tick++;
        while (cmds.TryDequeue(out var c)) Apply(c);
        var sb = new StringBuilder($"{{\"tick\":{tick},\"players\":[");
        bool first = true;
        foreach (var p in Utilities.GetPlayers()) // UNVERIFIED: Utilities.GetPlayers
        {
            var pawn = p.PlayerPawn.Value; // verified field m_hPlayerPawn
            if (pawn == null) continue;
            var o = pawn.AbsOrigin; var v = pawn.AbsVelocity; var a = pawn.EyeAngles; // UNVERIFIED: AbsOrigin/EyeAngles
            var wep = pawn.WeaponServices?.ActiveWeapon.Value?.DesignerName ?? ""; // UNVERIFIED
            bool bomb = pawn.WeaponServices?.MyWeapons.Any(w => w.Value?.DesignerName == "weapon_c4") ?? false; // UNVERIFIED
            if (!first) sb.Append(','); first = false;
            sb.Append($"{{\"slot\":{p.Slot},\"team\":{p.TeamNum},\"pos\":[{F(o!.X)},{F(o.Y)},{F(o.Z)}],\"vel\":[{F(v.X)},{F(v.Y)},{F(v.Z)}],\"yaw\":{F(a!.Y)},\"pitch\":{F(a.X)},\"hp\":{pawn.Health},\"alive\":{(pawn.Health > 0 ? "true" : "false")},\"weapon\":\"{wep}\",\"has_bomb\":{(bomb ? "true" : "false")}}}");
        }
        sb.Append("],\"events\":[");
        lock (events) { sb.Append(string.Join(",", events)); events.Clear(); }
        sb.Append("]}\n");
        var b = Encoding.UTF8.GetBytes(sb.ToString());
        tx.Send(b, b.Length, engine);
    }

    void Apply(JsonElement c)
    {
        int slot = c.GetProperty("slot").GetInt32();
        var p = Utilities.GetPlayers().FirstOrDefault(x => x.Slot == slot && x.IsBot); // UNVERIFIED: IsBot
        var pawn = p?.PlayerPawn.Value;
        if (pawn == null) return;
        if (c.TryGetProperty("goto", out var g))
        {
            // Teleport fallback: step 4 u/tick (~256 u/s at 64 tick) toward target, face travel direction.
            float tx_ = g[0].GetSingle(), ty = g[1].GetSingle(), tz = g[2].GetSingle();
            var o = pawn.AbsOrigin!; float dx = tx_ - o.X, dy = ty - o.Y, d = MathF.Sqrt(dx * dx + dy * dy);
            if (d < 1f) return;
            float s = MathF.Min(4f, d) / d;
            pawn.Teleport(new Vector(o.X + dx * s, o.Y + dy * s, o.Z), new QAngle(0, MathF.Atan2(dy, dx) * 180f / MathF.PI, 0), new Vector(dx * s * 64, dy * s * 64, 0));
        }
        else
        {
            if (c.TryGetProperty("yaw", out var y) && c.TryGetProperty("pitch", out var pi))
                pawn.Teleport(null, new QAngle(pi.GetSingle(), y.GetSingle(), 0), null);
            if (c.TryGetProperty("buttons", out var b)) // UNVERIFIED: bot AI may overwrite this each tick
                pawn.MovementServices!.Buttons.ButtonStates[0] = b.GetUInt64();
        }
    }
}
