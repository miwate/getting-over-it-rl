using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using BepInEx;
using BepInEx.Logging;
using HarmonyLib;
using UnityEngine;
using UnityEngine.SceneManagement;

[BepInPlugin("goi-rl.bridge", "GOI RL Bridge", "0.2.0")]
public class Plugin : BaseUnityPlugin
{
    // Launch flags. Without them the game plays normally apart from the 1 Hz log line.
    // -goi-rl: RL mode. Skips the menu, serves the bridge on 127.0.0.1 (-goi-port N, default 5555), steps physics
    //          only on request, and never writes PlayerPrefs. -goi-connect N: dial a client listening on 127.0.0.1:N
    //          instead (for clients in WSL); -goi-host A: dial address A too, alternating
    //          with 127.0.0.1 (the WSL VM's own address, when WSL's localhost relay fails). -goi-dump: write engine-only data once per level load. -goi-native: at
    //          the same moment, dump the native Box2D world (NativeBox2D) to BepInEx/goi-rl-native-start.jsonl; and
    //          the only way to allow native memory reads at all (the bridge's 'n', 'w', 'W', 'g', the recorder's hooks).
    // -goi-colliders: draw the physics shapes over the game (see ColliderOverlay).
    static readonly string[] Args = Environment.GetCommandLineArgs();
    readonly bool rlMode = Args.Contains("-goi-rl");
    readonly bool dump = Args.Contains("-goi-dump");
#if GOI_186
    readonly bool native = false; // The recorder's native Box2D layout is specific to Unity 2020.
#else
    readonly bool native = Args.Contains("-goi-native");
#endif

    Rigidbody2D pot;
    float nextLog, dumpAt = float.MaxValue;
    bool menuSkipped;
    Server server;
    Game game;

    void Awake()
    {
        if (Args.Contains("-goi-colliders")) ColliderOverlay.Enable();
        if (!rlMode) return;
#if GOI_186
        string saveRoot = StrArg("-goi-save-root");
        if (string.IsNullOrEmpty(saveRoot) || !Directory.Exists(saveRoot))
        {
            Logger.LogError("Pass -goi-save-root with an existing directory for isolated RL saves.");
            Environment.Exit(2);
            return;
        }
        RlProfile.Root = Path.GetFullPath(saveRoot);
        if (Args.Contains("-goi-native")) Logger.LogWarning("Native recording is unavailable on game version 1.86.");
#endif
        Application.runInBackground = true; // off in the game's player settings, so unfocused instances would stall
        AudioListener.volume = 0f; // RL games start silent; rendering for a film turns the sound on (Game.SetRender)
        AudioListener.pause = true;
        Patches.Log = Logger;
        var harmony = Harmony.CreateAndPatchAll(typeof(Patches));
#if GOI_186
        try
        {
            if (RlProfile.TooLate)
                throw new InvalidOperationException("the game opened its saves before the plugin loaded. Set the entry point in BepInEx.cfg (README, Steam 1.86).");
            harmony.PatchAll(typeof(RlProfile));
            harmony.PatchAll(typeof(NoSteamProgress));
        }
        catch (Exception ex)
        {
            Logger.LogError($"Cannot isolate RL saves: {ex}");
            Environment.Exit(2);
            return;
        }
#endif
        harmony.PatchAll(typeof(VirtualMouse));
        NativeBox2D.Enabled = native;  // native memory reads and the step recorder: only with -goi-native
        if (native) RecordHooks.Install(harmony, Logger); // the step recorder's event hooks (GameRecord.cs), each guarded
        int patched = harmony.GetPatchedMethods().Count();
        Logger.LogInfo($"RL mode: {patched} methods patched");
    }

    void Start()
    {
        if (!rlMode) return;
        server = new Server(IntArg("-goi-port", 5555), Logger, IntArg("-goi-connect", 0), StrArg("-goi-host"));
        StartCoroutine(AnswerFrameRequests());
        SceneManager.sceneLoaded += (scene, _) => { if (scene.name == "Mian") game = new Game(); }; // before Start(): authored start pose
    }

    // A frame can only be read once rendering has finished, so frame requests are answered at the end of the frame. The
    // screen is read into one reused RGB24 texture: a fresh RGBA screenshot texture per frame (ScreenCapture) cost an
    // 8 MB allocation at 1080p, and the alpha the client then dropped.
    Texture2D grab;
    IEnumerator AnswerFrameRequests()
    {
        var endOfFrame = new WaitForEndOfFrame();
        while (true)
        {
            yield return endOfFrame;
            if (game != null && game.Render) game.RecordSound();
            if (!server.FramePending) continue;
            int w = Screen.width, h = Screen.height;
            if (grab == null || grab.width != w || grab.height != h)
            {
                if (grab != null) Destroy(grab);
                grab = new Texture2D(w, h, TextureFormat.RGB24, false);
            }
            grab.ReadPixels(new Rect(0, 0, w, h), 0, 0, false);
            server.SendFrame(grab);
        }
    }

    void Update()
    {
        if (rlMode)
        {
            if (!menuSkipped) SkipMenu();
            Cursor.lockState = CursorLockMode.None; // the game captures the mouse; a background RL instance shouldn't
            Cursor.visible = true;
            if (game != null && game.TrySetup()) server.Serve(game);
        }
        if (pot == null)
        {
            var player = GameObject.Find("Player");
            if (player == null) return;
            pot = player.GetComponent<Rigidbody2D>();
            dumpAt = Time.unscaledTime + 1f; // let every Start() run first
        }
        if ((dump || native) && Time.unscaledTime >= dumpAt)
        {
            dumpAt = float.MaxValue;
            if (dump) EngineDump.Write(Path.Combine(Paths.BepInExRootPath, "goi-rl-engine-dump.jsonl"), Logger);
            if (native) NativeBox2D.Write(Path.Combine(Paths.BepInExRootPath, "goi-rl-native-start.jsonl"), Logger);
        }
        if (Time.unscaledTime < nextLog) return;
        nextLog = Time.unscaledTime + 1f;
        var p = pot.position;
        Logger.LogInfo($"pot position=({p.x:F2}, {p.y:F2}) height={p.y:F2}");
    }

    void SkipMenu()
    {
        var loader = FindObjectOfType<Loader>();
        if (loader == null) return;
        var ready = (bool)typeof(Loader).GetField("loadFinished", BindingFlags.NonPublic | BindingFlags.Instance).GetValue(loader);
        if (!ready) return;
        loader.DoStart(); // releases the pending "Mian" activation; unlike StartGame it doesn't delete the save
        menuSkipped = true;
    }

    static string StrArg(string name)
    {
        int i = Array.IndexOf(Args, name);
        return i >= 0 && i + 1 < Args.Length ? Args[i + 1] : null;
    }

    static int IntArg(string name, int fallback)
    {
        int i = Array.IndexOf(Args, name);
        return i >= 0 && i + 1 < Args.Length && int.TryParse(Args[i + 1], out var v) ? v : fallback;
    }
}

#if GOI_186
// BepInEx loads the plugin at SaveBootstrap.Initialize, before the game's save repository opens.
[HarmonyPatch(typeof(GamePrefs), nameof(GamePrefs.Initialize))]
static class RlProfile
{
    public static string Root;

    // The game is opening its saves, or has: redirecting them now would leave this session on the player's real save.
    public static bool TooLate => Flag(typeof(SaveBootstrap), "starting") || Flag(typeof(GamePrefs), "initialized");

    static bool Flag(Type type, string name) =>
        (bool)(AccessTools.Field(type, name) ?? throw new MissingFieldException(type.Name, name)).GetValue(null);

    static IEnumerable<CodeInstruction> Transpiler(IEnumerable<CodeInstruction> instructions)
    {
        var getter = AccessTools.PropertyGetter(typeof(Application), nameof(Application.persistentDataPath));
        var code = instructions.ToList();
        code.Single(instruction => instruction.Calls(getter)).operand =
            AccessTools.Method(typeof(RlProfile), nameof(SaveRoot));
        return code;
    }

    static string SaveRoot() => Root;
}

[HarmonyPatch]
static class NoSteamProgress
{
    static IEnumerable<MethodBase> TargetMethods()
    {
        yield return AccessTools.Method(typeof(SteamProgressSync), "OnEnable");
        yield return AccessTools.Method(typeof(SteamProgressSync), "Update");
    }

    static bool Prefix() => false;
}
#endif

// Installed in RL mode only. The game's controller reads the mouse through Rewired; the agent's virtual mouse replaces
// it (and the gamepad sticks read 0), so a real mouse can't reach RL games either.
[HarmonyPatch]
static class VirtualMouse
{
    public static Vector2 Input;

    static MethodBase TargetMethod() => AccessTools.Method("Rewired.Player:GetAxis", new[] { typeof(string) });

    static bool Prefix(string actionName, ref float __result)
    {
        __result = actionName == "mouseX" ? Input.x : actionName == "mouseY" ? Input.y : 0f;
        return false;
    }
}

// Installed in RL mode only.
[HarmonyPatch]
static class Patches
{
    public static bool Won;
    public static ManualLogSource Log;
    static readonly HashSet<string> blocked = new HashSet<string>();

    // RL runs must never touch the player's save or settings (PlayerPrefs = the Windows registry). DeleteKey and
    // Save are native and can't be patched; the one deletion a level can trigger is the win, handled below.
    [HarmonyPrefix, HarmonyPatch(typeof(PlayerPrefs), nameof(PlayerPrefs.SetInt))]
    static bool SetInt(string key) => Block(key);

    [HarmonyPrefix, HarmonyPatch(typeof(PlayerPrefs), nameof(PlayerPrefs.SetFloat))]
    static bool SetFloat(string key) => Block(key);

    [HarmonyPrefix, HarmonyPatch(typeof(PlayerPrefs), nameof(PlayerPrefs.SetString))]
    static bool SetString(string key) => Block(key);

    static bool Block(string key)
    {
        if (blocked.Add(key)) Log.LogInfo($"blocked PlayerPrefs write: {key}");
        return false;
    }

    // The chapel's bat flock and the gift's are visual (the Bat prefab has no collider or body), but once they have
    // flown, BatGen and OpenGift destroy their own objects, which have colliders (the gift a body too). A restore can't
    // rebuild a destroyed physics object: the next load failed and the game quit. The chapel's flock flies in a game
    // that renders (as in the original game), and its trigger object stays: it re-arms once the bats are gone, so a
    // replay from before the chapel shows them again. A game that only trains never starts it. The gift's doesn't fly.
    [HarmonyPrefix, HarmonyPatch(typeof(BatGen), "OnTriggerEnter2D")]
    static bool Bats() => Game.Rendering;

    [HarmonyPrefix, HarmonyPatch(typeof(BatGen), "Update")]
    static bool KeepBatGen(BatGen __instance, ref bool ___done, ref int ___batsSpawned)
    {
        if (___done && __instance.transform.childCount <= 1)
        {
            __instance.batCam.gameObject.SetActive(false);
            ___done = false;
            ___batsSpawned = 0;
        }
        return false;
    }

    [HarmonyPrefix, HarmonyPatch(typeof(OpenGift), "OnCollisionEnter2D")]
    static bool NoGiftBats() => false;

    // Leaving the space zone through the top rolls the credits and deletes the save. In RL mode it only ends the episode:
    // the game's own ending never runs, so the save can't be deleted (a flag that let it run is gone on purpose).
    [HarmonyPrefix, HarmonyPatch(typeof(GravityControl), "OnTriggerExit2D")]
    static bool Win(GravityControl __instance, Collider2D coll)
    {
        var rb = coll.attachedRigidbody;
        if (rb == null || rb.position.y <= __instance.GetComponent<BoxCollider2D>().bounds.max.y - 5f) return true;
        Won = true;
        return false;
    }
}
