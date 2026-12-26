import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.TimeUnit;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Interleaved CPU A/B of two Juno jars over the REST API.
 * Usage: java Ab.java OUT_DIR ROUNDS WARMUPS HEAP JAR_A JAR_B MODEL...
 * Order alternates per round (A B, B A, ...) so slow drift does not favour one side.
 */
public class Ab {
    static final int PORT = 18099;
    static final int N_PROMPT = 128;
    static final int N_GEN = 64;
    static final int MEASURED = 2;
    static final HttpClient HTTP = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build();

    record Reply(int prompt, int completion, double ms, String text) {}

    public static void main(String[] a) throws Exception {
        Locale.setDefault(Locale.ROOT);
        Path out = Path.of(a[0]);
        int rounds = Integer.parseInt(a[1]);
        int warmups = Integer.parseInt(a[2]);
        String heap = a[3];
        Map<String, String> jars = Map.of("A", a[4], "B", a[5]);
        List<String> models = Arrays.asList(a).subList(6, a.length);
        Files.createDirectories(out);
        Path csv = out.resolve("runs.csv");
        Files.writeString(csv, "model,round,side,load_ms,pp_tokens,pp_tps,tg_tokens,tg_tps,peak_rss_mb,temp_start_c,mhz,governor,no_turbo\n");
        Map<String, List<Double>> readings = new TreeMap<>();
        Map<String, String> texts = new TreeMap<>();
        for (String model : models) {
            String name = Path.of(model).getFileName().toString();
            for (int r = 1; r <= rounds; r++) {
                for (String side : r % 2 == 1 ? List.of("A", "B") : List.of("B", "A")) {
                    run(out, csv, name, model, r, side, jars.get(side), heap, warmups, readings, texts);
                }
            }
        }
        report(out, models, readings, texts);
    }

    static void run(Path out, Path csv, String name, String model, int round, String side, String jar, String heap,
            int warmups, Map<String, List<Double>> readings, Map<String, String> texts) throws Exception {
        coolDown();
        long temp = maxTemp();
        Path log = out.resolve(name + "-r" + round + "-" + side + ".log");
        List<String> cmd = List.of(ProcessHandle.current().info().command().orElse("java"),
                "--enable-preview", "--enable-native-access=ALL-UNNAMED",
                "--add-opens", "java.base/java.lang=ALL-UNNAMED", "--add-opens", "java.base/java.nio=ALL-UNNAMED",
                "--add-modules", "jdk.incubator.vector", "-XX:+UseG1GC", "-Xmx" + heap, "-Djuno.byteOrder=BE",
                "-Djava.io.tmpdir=" + out.toAbsolutePath(),
                "-jar", jar, "--model-path", model, "--dtype", "FLOAT16", "--byteOrder", "BE",
                "--max-tokens", "" + N_GEN, "--temperature", "0", "--top-k", "0", "--top-p", "0",
                "--nodes", "1", "--local", "--cpu", "--api-port", "" + PORT);
        long t0 = System.nanoTime();
        // stdin stays an open pipe: the console exits on end of input
        Process p = new ProcessBuilder(cmd).directory(out.toFile()).redirectErrorStream(true)
                .redirectOutput(log.toFile()).start();
        try {
            waitHealthy(p, log);
            double load = (System.nanoTime() - t0) / 1e6;
            String id = first(get("/v1/models"), "\"id\"\\s*:\\s*\"([^\"]+)\"");
            int measured = chat(id, words(N_PROMPT), 1, 0).prompt;
            String prompt = words(Math.max(1, 2 * N_PROMPT - measured));
            for (int i = 0; i < warmups; i++) {
                chat(id, vary(prompt, i), 1, 0);
                chat(id, "Tell a story.", N_GEN, N_GEN);
            }
            List<Double> pp = new ArrayList<>();
            List<Double> tg = new ArrayList<>();
            Reply last = null, gen = null;
            for (int i = 0; i < MEASURED; i++) {
                last = chat(id, vary(prompt, 100 + i), 1, 0);
                pp.add(last.prompt / (last.ms / 1000));
                gen = chat(id, "Tell a story.", N_GEN, N_GEN);
                tg.add(gen.completion / (gen.ms / 1000));
            }
            double ppMed = median(pp), tgMed = median(tg), rss = peakRssMb(p.pid());
            add(readings, name + "|pp|" + side, ppMed);
            add(readings, name + "|tg|" + side, tgMed);
            add(readings, name + "|load|" + side, load);
            add(readings, name + "|rss|" + side, rss);
            texts.merge(name + "|" + side, gen.text, (x, y) -> x.equals(y) ? x : "(differs between rounds)");
            String line = String.format("%s,%d,%s,%.0f,%d,%.3f,%d,%.3f,%.0f,%d,%s,%s,%s%n", name, round, side, load,
                    last.prompt, ppMed, gen.completion, tgMed, rss, temp, mhz(),
                    read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
                    read("/sys/devices/system/cpu/intel_pstate/no_turbo"));
            Files.writeString(csv, line, StandardOpenOption.APPEND);
            System.out.print(line);
        } finally {
            p.destroy();
            if (!p.waitFor(20, TimeUnit.SECONDS)) p.destroyForcibly().waitFor();
        }
    }

    static void report(Path out, List<String> models, Map<String, List<Double>> rd, Map<String, String> texts)
            throws IOException {
        StringBuilder sb = new StringBuilder();
        for (String m : models) {
            String n = Path.of(m).getFileName().toString();
            sb.append("\n").append(n).append("\n");
            for (String k : List.of("pp", "tg", "load", "rss")) {
                List<Double> x = rd.get(n + "|" + k + "|A"), y = rd.get(n + "|" + k + "|B");
                sb.append(String.format("  %-5s A %s | B %s | B/A %.3f%n", k, stat(x), stat(y), median(y) / median(x)));
            }
            sb.append("  same greedy text: ").append(texts.get(n + "|A").equals(texts.get(n + "|B"))).append("\n");
            sb.append("  A: ").append(texts.get(n + "|A")).append("\n  B: ").append(texts.get(n + "|B")).append("\n");
        }
        Files.writeString(out.resolve("summary.txt"), sb);
        System.out.print(sb);
    }

    static String stat(List<Double> v) {
        double med = median(v), min = v.stream().min(Double::compare).get(), max = v.stream().max(Double::compare).get();
        return String.format("%9.2f [%.2f..%.2f]%s", med, min, max, (max - min) / med > 0.15 ? " NOISY" : "");
    }

    static double median(List<Double> v) {
        List<Double> s = v.stream().sorted().toList();
        int n = s.size();
        return n % 2 == 1 ? s.get(n / 2) : (s.get(n / 2 - 1) + s.get(n / 2)) / 2;
    }

    static void add(Map<String, List<Double>> m, String k, double v) {
        m.computeIfAbsent(k, _ -> new ArrayList<>()).add(v);
    }

    static String words(int n) {
        return "x" + " x".repeat(n - 1);
    }

    /** A different first word per request, so no prefix cache can skip the prefill. */
    static String vary(String prompt, int i) {
        return (char) ('a' + i % 23) + prompt.substring(1);
    }

    static Reply chat(String id, String prompt, int max, int min) throws Exception {
        String body = "{\"model\":\"" + id + "\",\"messages\":[{\"role\":\"user\",\"content\":\"" + prompt
                + "\"}],\"max_tokens\":" + max + ",\"temperature\":0,\"stream\":false"
                + (min > 0 ? ",\"min_tokens\":" + min : "") + "}";
        HttpRequest rq = HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + PORT + "/v1/chat/completions"))
                .header("Content-Type", "application/json").timeout(Duration.ofMinutes(10))
                .POST(HttpRequest.BodyPublishers.ofString(body)).build();
        long t = System.nanoTime();
        HttpResponse<String> rs = HTTP.send(rq, HttpResponse.BodyHandlers.ofString());
        double ms = (System.nanoTime() - t) / 1e6;
        if (rs.statusCode() != 200) throw new IOException("HTTP " + rs.statusCode() + " " + rs.body());
        String j = rs.body();
        return new Reply(Integer.parseInt(first(j, "\"prompt_tokens\"\\s*:\\s*(\\d+)")),
                Integer.parseInt(first(j, "\"completion_tokens\"\\s*:\\s*(\\d+)")), ms,
                first(j, "\"content\"\\s*:\\s*\"((?:[^\"\\\\]|\\\\.)*)\""));
    }

    static String get(String path) throws Exception {
        return HTTP.send(HttpRequest.newBuilder(URI.create("http://127.0.0.1:" + PORT + path)).build(),
                HttpResponse.BodyHandlers.ofString()).body();
    }

    static void waitHealthy(Process p, Path log) throws Exception {
        for (int i = 0; i < 3000; i++) {
            if (!p.isAlive()) throw new IOException("engine exited, see " + log);
            try {
                HttpResponse<String> r = HTTP.send(HttpRequest.newBuilder(
                        URI.create("http://127.0.0.1:" + PORT + "/v1/cluster/health")).build(),
                        HttpResponse.BodyHandlers.ofString());
                if (r.statusCode() == 200) return;
            } catch (IOException notYet) {
                // not listening yet
            }
            Thread.sleep(100);
        }
        throw new IOException("engine not healthy, see " + log);
    }

    static String first(String s, String re) {
        Matcher m = Pattern.compile(re).matcher(s);
        if (!m.find()) throw new IllegalStateException("no " + re + " in " + s);
        return m.group(1);
    }

    /** Waits until the hottest sensor is at most 60 C, two minutes at most. */
    static void coolDown() throws Exception {
        Thread.sleep(5000);
        for (int i = 0; i < 24 && maxTemp() > 60; i++) Thread.sleep(5000);
    }

    static long maxTemp() throws IOException {
        long max = 0;
        try (var d = Files.newDirectoryStream(Path.of("/sys/class/thermal"), "thermal_zone*")) {
            for (Path z : d) {
                try {
                    max = Math.max(max, Long.parseLong(Files.readString(z.resolve("temp")).trim()) / 1000);
                } catch (IOException | NumberFormatException unreadable) {
                    // some sensors refuse reads
                }
            }
        }
        return max;
    }

    static double peakRssMb(long pid) throws IOException {
        return Double.parseDouble(first(Files.readString(Path.of("/proc/" + pid + "/status")), "VmHWM:\\s+(\\d+)")) / 1024;
    }

    static String mhz() throws IOException {
        return "" + Long.parseLong(read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")) / 1000;
    }

    static String read(String f) throws IOException {
        return Files.readString(Path.of(f)).trim();
    }
}
