package cab.ml.juno.kit;
import java.nio.file.Path; import cab.ml.juno.node.GgufReader; import cab.ml.juno.tokenizer.GgufTokenizer;
public class Par { public static void main(String[] a) throws Exception { for(String m:a) try(GgufReader r=GgufReader.open(Path.of(m))){ GgufTokenizer t=GgufTokenizer.load(r);
 var c=TokenizerParityProbe.compare(Path.of(m).getFileName().toString(), t::encode); System.out.println("RESULT "+c.passed()+" "+c.name()+": "+c.detail()); } System.exit(0);} }
