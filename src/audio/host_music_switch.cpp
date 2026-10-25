/**
 * @file        host_music_switch.cpp
 *
 * @brief       FH1-nx: the host music player (host_music.h) on the Switch, which has no SDL output stream for it: it
 *              finds nothing to play, so the title's own music always plays and XmpApp never reports a host player.
 */

#include <rex/audio/host_music.h>

namespace rex::audio {

bool HostMusicHasTheMusic() {
  return false;
}

struct HostMusicPlayer::Impl {};

HostMusicPlayer& HostMusicPlayer::Get() {
  static HostMusicPlayer player;
  return player;
}

HostMusicPlayer::HostMusicPlayer() : impl_(std::make_unique<Impl>()) {}
HostMusicPlayer::~HostMusicPlayer() = default;

std::vector<std::filesystem::path> HostMusicPlayer::FindTracks(const std::filesystem::path&) {
  return {};
}
bool HostMusicPlayer::CanDecodeMp3() {
  return false;
}
bool HostMusicPlayer::Play(const std::filesystem::path&) {
  return false;
}
void HostMusicPlayer::Stop() {}
void HostMusicPlayer::SetPaused(bool) {}
void HostMusicPlayer::Next() {}
void HostMusicPlayer::Previous() {}
void HostMusicPlayer::SetVolume(float) {}
void HostMusicPlayer::SetShuffle(bool) {}
HostMusicPlayer::Status HostMusicPlayer::GetStatus() const {
  return {};
}
void HostMusicPlayer::SetActiveCallback(std::function<void(bool)>) {}
void HostMusicPlayer::Close() {}
std::vector<float> HostMusicPlayer::DecodeForTest(const std::filesystem::path&, int& sample_rate) {
  sample_rate = 0;
  return {};
}

}  // namespace rex::audio
