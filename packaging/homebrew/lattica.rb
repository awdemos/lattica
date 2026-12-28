class Lattica < Formula
  desc "Post-quantum distributed model quantization pipeline"
  homepage "https://github.com/awdemos/lattica"
  url "https://github.com/awdemos/lattica/releases/download/v0.1.0/lattica-0.1.0-source.tar.gz"
      sha256 "77052bdd5157aaf1cbdef570f312ac4875a44c5383da9ef9ae47b5e239cbb80c"
  license :cannot_represent

  depends_on "rust" => :build

  def install
    system "cargo", "build", "--release", "--locked",
      "-p", "lattica-cli", "-p", "lattica-server", "-p", "lattica-worker"
    bin.install "target/release/lattica"
    bin.install "target/release/lattica-server"
    bin.install "target/release/lattica-worker"
  end

  service do
    run [opt_bin/"lattica-server", "--bind", "127.0.0.1:8484",
         "--store-dir", var/"lattica/store",
         "--database-url", "sqlite:#{var}/lattica/lattica.db"]
    keep_alive true
    log_path var/"log/lattica-server.log"
    error_log_path var/"log/lattica-server.log"
  end

  test do
    assert_system bin/"lattica", "--help"
    assert_system bin/"lattica-server", "--help"
  end
end