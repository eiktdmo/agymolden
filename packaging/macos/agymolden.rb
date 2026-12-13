cask "agymolden" do
  version "1.2.2"
  sha256 :no_check

  url "https://github.com/eiktdmo/agymolden/releases/download/v#{version}/AgyMolden-#{version}-macOS.dmg"
  name "AgyMolden"
  desc "Molden-inspired 3D Z-Matrix molecular builder and quantum chemistry suite"
  homepage "https://github.com/eiktdmo/agymolden"

  depends_on macos: ">= :monterey"

  app "AgyMolden.app"
  binary "#{appdir}/AgyMolden.app/Contents/MacOS/agymolden"

  zap trash: [
    "~/.config/AgyMolden",
    "~/Library/Application Support/AgyMolden",
    "~/Library/Logs/agymolden",
    "~/Library/Preferences/org.agymolden.AgyMolden.plist",
  ]
end
