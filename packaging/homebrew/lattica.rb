class Lattica < Formula
  desc "Post-quantum distributed model quantization pipeline"
  homepage "https://github.com/awdemos/lattica"
  url "https://github.com/awdemos/lattica/archive/refs/tags/v0.1.0.tar.gz"
  # TODO: update this sha256 when the v0.1.0 tag tarball is published.
  # Compute with: curl -sL <url> | sha256sum
  sha256 "0000000000000000000000000000000000000000000000000000000000000000"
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