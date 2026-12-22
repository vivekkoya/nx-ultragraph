
            /// Returns the `rustc` SemVer version and additional metadata
            /// like the git short hash and build date.
            pub fn version_meta() -> VersionMeta {
                VersionMeta {
                    semver: Version {
                        major: 1,
                        minor: 100,
                        patch: 1,
                        pre: Prerelease::new("").unwrap(),
                        build: BuildMetadata::new("").unwrap(),
                    },
                    host: "x86_64-unknown-linux-gnu".to_owned(),
                    short_version_string: "rustc 1.100.1 (20ddd0171 2026-11-25)".to_owned(),
                    commit_hash: Some("20ddd01716a87c0fcf06ae4752d85a4abc15bcdf".to_owned()),
                    commit_date: Some("2026-11-25".to_owned()),
                    build_date: None,
                    channel: Channel::Stable,
                    llvm_version: Some(LlvmVersion{ major: 23, minor: 1 }),
                }
            }
            